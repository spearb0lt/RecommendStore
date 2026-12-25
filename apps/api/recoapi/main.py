"""The API application.

`create_app()` builds an app from explicit parts (tests pass a small catalog and an in-memory
database); `app` at the bottom is the production entry point: `uvicorn recoapi.main:app`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker
from starlette.responses import JSONResponse

from reco.llm.layer import LlmLayer
from reco.serving.catalog import Catalog
from reco.serving.engine import Engine, ModelStore
from reco.serving.policy import PolicyBook, load_policies
from recoapi import metrics
from recoapi.db import make_engine, make_session_factory
from recoapi.models import PolicyRow
from recoapi.routers import catalog as catalog_router
from recoapi.routers import commerce as commerce_router
from recoapi.routers import experiments as experiments_router
from recoapi.routers import lab as lab_router
from recoapi.routers import llm as llm_router
from recoapi.routers import ops as ops_router
from recoapi.routers import recs as recs_router
from recoapi.routers import session as session_router
from recoapi.routers import simulator as simulator_router
from recoapi.services import llm as llm_service
from recoapi.services import monitors as monitors_service
from recoapi.services import rollout as rollout_service
from recoapi.settings import Settings, get_settings
from recoapi.state import AppState, load_personas

log = logging.getLogger("recoapi")


def snapshot_policies(factory: sessionmaker[Session], book: PolicyBook) -> None:
    """Record every policy configuration that can serve, so a logged decision can be reproduced later."""
    with factory() as db:
        for p in book.policies.values():
            config = {
                "retrievers": [{"model": r.model, "weight": r.weight, "n": r.n} for r in p.retrievers],
                "ranker": p.ranker,
                "rerankers": list(p.rerankers),
                "exploration": p.explore.to_json(),
                "fallback": p.fallback,
                "trained_on": p.trained_on,
            }
            digest = hashlib.blake2b(json.dumps(config, sort_keys=True).encode(), digest_size=8).hexdigest()
            exists = db.scalar(
                select(PolicyRow.id).where(PolicyRow.policy_id == p.id, PolicyRow.config_hash == digest)
            )
            if exists is None:
                db.add(
                    PolicyRow(
                        policy_id=p.id, name=p.name, version=p.version, config_hash=digest, config=config
                    )
                )
        db.commit()


def create_app(
    settings: Settings | None = None,
    catalog: Catalog | None = None,
    engine: Engine | None = None,
    session_factory: sessionmaker[Session] | None = None,
    state_overrides: dict | None = None,
    llm: LlmLayer | bool = False,
) -> FastAPI:
    """`llm=True` builds the LLM layer from configs/llm.yaml and the keys file (the production app
    does); a ready `LlmLayer` is used as given; the default leaves the app without one, so an app
    built for tests can never reach a real provider."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cat = catalog or Catalog.load()
        eng = engine or Engine(cat, load_policies(), ModelStore())
        factory = session_factory or make_session_factory(make_engine(settings.database_url))
        state = AppState(settings=settings, catalog=cat, engine=eng, db=factory)
        state.personas = load_personas(None, cat)
        for key, value in (state_overrides or {}).items():
            setattr(state, key, value)
        try:
            snapshot_policies(factory, eng.book)
        except Exception as exc:  # the API can still browse the catalog without a database
            log.warning("could not snapshot policies: %s", type(exc).__name__)
        llm_service.install(state, llm)
        app.state.reco = state
        monitors_service.attach(state)  # the monitor gauges are on /metrics from the first scrape
        yield
        rollout_service.shutdown(state)  # stops the shadow worker thread
        llm_service.shutdown(state)

    app = FastAPI(
        title="RecommendStore API",
        version="0.1.0",
        description="Storefront and recommendation API. See docs/api-contract.md.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["content-type", "x-reco-internal"],
    )

    @app.middleware("http")
    async def observe(request: Request, call_next):
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("unhandled error on %s %s", request.method, request.url.path)
            response = JSONResponse({"detail": "Something went wrong on our side."}, status_code=500)
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        metrics.REQUESTS.labels(request.method, path, str(response.status_code)).inc()
        metrics.LATENCY.labels(path).observe(time.perf_counter() - t0)
        response.headers["x-content-type-options"] = "nosniff"
        response.headers["cache-control"] = response.headers.get("cache-control", "no-store")
        return response

    for r in (
        session_router,
        catalog_router,
        recs_router,
        commerce_router,
        lab_router,
        experiments_router,
        llm_router,
        simulator_router,
        ops_router,
    ):
        app.include_router(r.router)
    return app


_app: FastAPI | None = None


def __getattr__(name: str):
    # the production app is built on first access, so importing this module (tests, tools) loads no data
    global _app
    if name == "app":
        if _app is None:
            _app = create_app(llm=True)
        return _app
    raise AttributeError(name)
