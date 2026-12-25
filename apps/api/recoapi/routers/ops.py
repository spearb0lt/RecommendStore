"""Health, readiness and Prometheus metrics."""

from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import text

from recoapi import schemas as S
from recoapi.deps import State
from recoapi.metrics import MODELS_LOADED
from recoapi.services import registry as registry_service

router = APIRouter(tags=["ops"])


def _db_ok(state) -> bool:
    try:
        with state.db() as db:
            db.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


@router.get("/healthz", response_model=S.Health)
def healthz(state: State):
    db_ok = _db_ok(state)
    engine = state.engine
    loaded = sum(engine.available(p) for p in engine.book.policies)
    return {
        "status": "ok" if db_ok and loaded > 0 else "degraded",
        "profile": state.settings.reco_profile,
        "dataset_version": state.catalog.version,
        "artifacts_version": state.extras.get("artifacts_version"),
        "policies_loaded": loaded,
        "db": db_ok,
        "uptime_s": round(time.time() - state.started, 1),
    }


@router.get("/readyz")
def readyz(state: State, response: Response):
    ready = _db_ok(state) and state.catalog.n_items > 0
    if not ready:
        response.status_code = 503
    return {"ready": ready}


@router.get("/metrics")
def metrics(state: State):
    MODELS_LOADED.set(len(state.engine.models.loaded()))
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def _internal(request: Request, state) -> bool:
    token = state.settings.internal_token
    return bool(token) and request.headers.get("x-reco-internal") == token


@router.get("/v1/ops/registry")
def registry_status(state: State):
    """Which champion and challenger aliases the gateway resolved, and which it refused."""
    return registry_service.status(state)


@router.post("/v1/ops/registry/reload")
def registry_reload(request: Request, state: State):
    """The reload signal of PLAN.md 12.2: read the aliases again and apply them. Internal only:
    the request must carry the token of INTERNAL_TOKEN in the header X-Reco-Internal."""
    if not _internal(request, state):
        raise HTTPException(403, "This endpoint is for the operator.")
    return registry_service.reload(state)
