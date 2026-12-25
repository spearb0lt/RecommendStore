"""A complete API over the synthetic catalog and an in-memory SQLite database."""

from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def _clean_rate_limit_window():
    """The rate limiter is one object for the whole process and every test client has the same
    address. Without this, a test of an app with the default limit (the demo app, 600 a minute)
    fails when the tests before it happened to send that many requests within the same minute."""
    from recoapi import deps

    deps._limiter._hits.clear()


@pytest.fixture()
def api(tiny_ds, tiny_frames, tiny_catalog, tiny_engine, tmp_path):
    from recoapi.db import Base, make_engine, make_session_factory
    from recoapi.loader import load_catalog
    from recoapi.main import create_app
    from recoapi.settings import Settings
    from recoapi.state import PersonaData

    from reco.bandits.config import SelectorBook
    from reco.data.store import VAL
    from reco.experiments.config import ExperimentBook
    from reco.ops.rollout import RolloutBook

    # TEST_DATABASE_URL points the same tests at a real Postgres (CI does; so can you, with the
    # Compose `core` profile up). Without it they run on a SQLite file of their own. A file, not an
    # in-memory database: in memory every session shares one connection and one transaction, so the
    # shadow worker's thread and a request could undo each other's uncommitted writes.
    url = os.environ.get("TEST_DATABASE_URL") or f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    engine = make_engine(url)
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    factory = make_session_factory(engine)
    load_catalog(factory, frames=tiny_frames)
    hist = tiny_ds.histories(VAL)
    personas = {
        u: PersonaData(
            id=u,
            label=f"Persona {u}",
            description="A synthetic shopper.",
            top_departments=["home"],
            n_interactions=len(hist.of(u)),
            history=hist.of(u).tolist(),
            sample_items=hist.of(u).tolist()[-3:],
        )
        for u in (4, 11)
    }
    settings = Settings(
        database_url=url,
        session_secret="test-secret-value",
        rate_limit_per_minute=100_000,
        auth_rate_limit_per_minute=100_000,
        reco_kafka_bootstrap="",  # never a real broker from a developer's .env.local
        otel_exporter_otlp_endpoint="",  # and never a real collector
        reco_registry_uri="",  # nor a real registry
        reco_rollout_file="",  # nor a rollout plan of a local run
        reco_monitor_traffic="",  # nor a run's choice of which traffic the monitors read
        internal_token="test-internal-token",
    )
    app = create_app(
        settings=settings,
        catalog=tiny_catalog,
        engine=tiny_engine,
        session_factory=factory,
        # an empty experiment book: these tests must not depend on what configs/experiments.yaml is
        # running today (tests of the experiments put their own book in `extras`)
        state_overrides={
            "personas": personas,
            "lab_dir": tmp_path,
            "extras": {"experiments": ExperimentBook(), "bandits": SelectorBook(), "rollout": RolloutBook()},
        },
    )
    with TestClient(app, headers={"user-agent": "pytest-browser"}) as client:
        client.factory = factory  # type: ignore[attr-defined]
        client.app_state = app.state.reco  # type: ignore[attr-defined]
        yield client
    engine.dispose()


@pytest.fixture()
def db(api):
    with api.factory() as session:
        yield session
