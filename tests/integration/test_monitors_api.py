"""The recommender monitors over the real tables: what is counted, the three states, the Lab
document, the tiles in the health document, and the gauges on /metrics with their lazy refresh."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from prometheus_client.parser import text_string_to_metric_families
from recoapi.models import Assignment, Impression, Outcome
from recoapi.services import experiments as experiments_service
from recoapi.services import monitors as service
from recoapi.services import rollout as rollout_service
from sqlalchemy import select

from reco.experiments.config import parse_experiments
from reco.ops.monitors import ALARM, NO_DATA, OK, MonitorConfig, kish_ess
from reco.ops.rollout import parse_rollouts

SURFACE = "home_trending"


def ok(resp, status: int = 200):
    assert resp.status_code == status, f"{resp.status_code}: {resp.text[:400]}"
    return resp.json()


@pytest.fixture(autouse=True)
def _stop_the_shadow_worker(api):
    yield
    rollout_service.shutdown(api.app_state)


def configure(api, **over) -> MonitorConfig:
    cfg = MonitorConfig(**{"min_impressions": 5, "refresh_seconds": 0, **over})
    api.app_state.extras[service.CONFIG] = cfg
    api.app_state.extras.pop(service.CACHE, None)
    return cfg


def new_visitor(api) -> str:
    api.cookies.clear()
    return ok(api.get("/v1/session"))["visitor_id"]


def rail(api, surface: str = SURFACE, **params):
    return ok(api.get("/v1/recommendations", params={"surface": surface, **params}))


def click(api, res, position: int = 0):
    item = res["items"][position]["item"]["id"]
    body = {
        "events": [{"type": "click", "item_id": item, "request_id": res["request_id"], "position": position}]
    }
    return ok(api.post("/v1/events", json=body), 202)


def readings(api, db, now: datetime | None = None) -> dict[tuple[str, str, str, str], object]:
    snap = service.compute(db, api.app_state, now)
    return {r.labels(): r for r in snap.readings}


def impression(
    db,
    ts: datetime,
    policy: str = "trending",
    items=(1, 2, 3),
    clicked: bool = False,
    propensity: float = 0.5,
    **over,
) -> str:
    """One impression row written directly, as the request path would, at a chosen time."""
    request_id = uuid.uuid4().hex
    db.add(
        Impression(
            request_id=request_id,
            ts=ts,
            visitor_id=uuid.uuid4().hex,
            surface=SURFACE,
            policy_id=policy,
            policy_version="1",
            exploration={},
            rng_seed=1,
            context_snapshot={},
            slate=[
                {"item": int(item), "position": pos, "score": 1.0, "propensity": propensity, "sampled": True}
                for pos, item in enumerate(items)
            ],
            latency_ms=over.pop("latency_ms", 4.0),
            **over,
        )
    )
    if clicked:
        db.add(
            Outcome(
                ts=ts, visitor_id="v", request_id=request_id, position=0, event_type="click", item_id=items[0]
            )
        )
    return request_id


def test_rates_propensities_and_exposure_are_computed_from_the_event_log(api, db):
    configure(api)
    state = api.app_state
    served: set[int] = set()
    clicks = 0
    n = 24
    for i in range(n):
        new_visitor(api)
        res = rail(api)
        served.update(r["item"]["id"] for r in res["items"])
        if i % 3 == 0:
            click(api, res)
            clicks += 1
    # a crawler's request is logged but never counted
    api.cookies.clear()
    ok(api.get("/v1/recommendations", params={"surface": SURFACE}, headers={"user-agent": "Googlebot/2.1"}))
    got = readings(api, db)
    ctr = got[("ctr", "trending", SURFACE, "")]
    assert ctr.samples == n and ctr.value == pytest.approx(clicks / n)
    assert ctr.state == NO_DATA  # nothing in the previous window to compare with
    assert got[("atc_rate", "trending", SURFACE, "")].value == 0.0
    latency = got[("latency_p95_ms", "trending", "", "")]
    assert latency.state == OK and 0 < latency.value < 150 and latency.samples == n
    assert got[("fallback_rate", "trending", "", "")].state == OK
    prop = got[("min_propensity", "trending", SURFACE, "")]
    assert prop.state == OK and 0 < prop.value <= 1 and prop.samples == n
    # the effective sample size is Kish's formula over the logged position-0 propensities
    weights = [
        1.0 / imp.slate[0]["propensity"]
        for imp in db.scalars(select(Impression).where(Impression.is_bot.is_(False)))
    ]
    ess = got[("ess_ratio", "trending", SURFACE, "")]
    assert ess.value == pytest.approx(kish_ess(weights) / n) and 0 < ess.value <= 1
    assert prop.value <= min(1.0 / w for w in weights)
    # trending is a head baseline: it is exempt from the coverage and popularity monitors by default
    assert ("coverage", "trending", "", "") not in got
    cold = got[("cold_item_share", "", "", "")]
    assert cold.samples == n and 0.0 <= cold.value <= 1.0
    # without the exemption, coverage is the distinct items served over the catalog
    configure(api, head_exempt=())
    got = readings(api, db)
    assert got[("coverage", "trending", "", "")].value == pytest.approx(len(served) / state.catalog.n_items)
    pop = got[("popularity_percentile", "trending", "", "")]
    assert 0.5 < pop.value <= 1.0  # a popularity-driven rail serves the head


def test_too_few_impressions_is_no_data_not_ok(api, db):
    configure(api, min_impressions=100)
    for _ in range(3):
        new_visitor(api)
        rail(api)
    got = readings(api, db)
    states = {key[0]: r.state for key, r in got.items() if key[1] in ("trending", "")}
    for name in ("ctr", "latency_p95_ms", "fallback_rate", "min_propensity", "ess_ratio", "cold_item_share"):
        assert states[name] == NO_DATA, name
    assert got[("drift_features_in_alarm", "", "", "")].state == NO_DATA  # no drift report in this Lab folder


def test_a_click_through_drop_against_the_previous_window_is_an_alarm(api, db):
    configure(api, window_hours=1, min_impressions=10, max_ctr_drop=0.5)
    now = datetime.now(UTC)
    for i in range(40):  # the hour before last: 50% of impressions clicked
        impression(db, now - timedelta(minutes=90), clicked=i % 2 == 0)
    for i in range(40):  # the last hour: 10%
        impression(db, now - timedelta(minutes=30), clicked=i % 10 == 0)
    for _ in range(40):  # another policy held its rate
        impression(db, now - timedelta(minutes=90), policy="popular", clicked=True)
        impression(db, now - timedelta(minutes=30), policy="popular", clicked=True)
    # rows that must not count: a crawler's, an internal request's, a simulated visitor's
    for flag in ("is_bot", "is_internal", "is_simulated"):
        impression(db, now - timedelta(minutes=30), clicked=True, **{flag: True})
    db.commit()
    got = readings(api, db, now)
    dropped = got[("ctr", "trending", SURFACE, "")]
    assert dropped.state == ALARM and dropped.value == pytest.approx(0.10) and dropped.samples == 40
    assert got[("ctr", "popular", SURFACE, "")].state == OK
    # with simulated traffic included, the simulated row counts and the badge says so
    configure(api, window_hours=1, min_impressions=10, traffic="all")
    assert readings(api, db, now)[("ctr", "trending", SURFACE, "")].samples == 41
    doc = ok(api.get("/v1/lab/docs/monitors"))["data"]
    assert any("simulated" in b["label"].lower() for b in doc["badges"])


def test_propensities_too_small_for_off_policy_evaluation_are_an_alarm(api, db):
    configure(api, min_impressions=10, min_propensity=1e-3, min_ess_ratio=0.5)
    now = datetime.now(UTC)
    for i in range(30):  # one impression in thirty was all but impossible: it dominates the weights
        impression(db, now - timedelta(minutes=5), policy="rp3beta", propensity=1e-5 if i == 0 else 0.5)
    for _ in range(30):
        impression(db, now - timedelta(minutes=5), policy="itemknn", propensity=0.25)
    db.commit()
    got = readings(api, db, now)
    assert got[("min_propensity", "rp3beta", SURFACE, "")].state == ALARM
    assert got[("min_propensity", "rp3beta", SURFACE, "")].value == pytest.approx(1e-5)
    ess = got[("ess_ratio", "rp3beta", SURFACE, "")]
    assert ess.state == ALARM and ess.value < 0.1  # about one effective impression out of thirty
    assert got[("min_propensity", "itemknn", SURFACE, "")].state == OK
    assert got[("ess_ratio", "itemknn", SURFACE, "")].value == pytest.approx(1.0)  # equal weights


def test_a_sample_ratio_mismatch_of_a_running_experiment_is_an_alarm(api, db):
    configure(api)
    state = api.app_state
    exp = {
        "name": "Trending against popular", "surfaces": [SURFACE], "status": "running", "salt": "t1",
        "variants": [{"name": "control", "policy": "trending"}, {"name": "treatment", "policy": "popular"}],
    }  # fmt: skip
    state.extras[experiments_service.BOOK] = parse_experiments(
        {"experiments": {"trend_test": exp}}, policies=set(state.engine.book.policies)
    )
    state.extras.pop(experiments_service.SYNCED, None)
    new_visitor(api)
    rail(api)  # the first exposure; far too few to test
    key = ("srm_p_value", "", "", "trend_test")
    assert readings(api, db)[key].state == NO_DATA
    for i in range(300):  # 200 against 100 under a 50/50 design
        db.add(
            Assignment(
                experiment_id="trend_test",
                visitor_id=uuid.uuid4().hex,
                variant="control" if i % 3 else "treatment",
            )
        )
    db.commit()
    srm = readings(api, db)[key]
    assert srm.state == ALARM and srm.value < 0.001 and srm.samples == 301


def test_shadow_health_is_a_monitor(api, db):
    configure(api, min_shadow_requests=5)
    state = api.app_state
    state.extras[rollout_service.BOOK] = parse_rollouts(
        {"rollouts": {SURFACE: {"challenger": "popular", "mode": "shadow"}}},
        policies=set(state.engine.book.policies),
        defaults=rollout_service.champions(state),
    )
    key = ("shadow_error_rate", "", SURFACE, "")
    assert readings(api, db)[key].state == NO_DATA  # defined, nothing logged yet
    for _ in range(8):
        new_visitor(api)
        rail(api)
    assert rollout_service.drain(state)
    got = readings(api, db)
    assert got[key].state == OK and got[key].value == 0.0 and got[key].samples == 8
    drops = got[("shadow_drop_rate", "", "", "")]
    assert drops.state == OK and drops.value == 0.0 and drops.samples == 8


def test_the_lab_document_and_the_health_tiles(api, db):
    configure(api)
    for _ in range(6):
        new_visitor(api)
        rail(api)
    body = ok(api.get("/v1/lab/docs/monitors"))
    assert body["kind"] == "monitors" and body["generated_at"]
    doc = body["data"]
    assert [s["id"] for s in doc["sections"]] == ["status", "rollout", "definitions"]
    status = doc["sections"][0]
    table = next(b for b in status["blocks"] if b["type"] == "table")
    assert {row["state"] for row in table["rows"]} <= {OK, ALARM, NO_DATA}
    assert any(row["monitor"] == "latency_p95_ms" and row["policy"] == "trending" for row in table["rows"])
    cards = next(b for b in status["blocks"] if b["type"] == "cards")
    counts = {c["label"]: int(c["value"].replace(",", "")) for c in cards["items"][:3]}
    assert sum(counts.values()) == len(table["rows"])
    definitions = str(doc["sections"][-1]["blocks"])
    assert all(name in definitions for name in ("process_resident_mb", "policy_model_mb", "dead_image_share"))
    assert "Not implemented" not in definitions
    # the health document carries the tiles
    health = ok(api.get("/v1/lab/docs/health"))["data"]
    tiles = [
        b for b in health["blocks"] if b["type"] == "cards" and b["items"][0]["label"] == "Monitors in alarm"
    ]
    assert len(tiles) == 1 and int(tiles[0]["items"][0]["value"]) == counts["In alarm"]


def test_memory_and_image_links_are_monitors(api, db):
    from reco.ops import images

    configure(api, max_resident_mb=100_000, min_image_checks=10)
    new_visitor(api)
    rail(api)
    got = readings(api, db)
    process = got[("process_resident_mb", "", "", "")]
    assert process.state == OK and process.value > 10  # a Python process with the test catalog
    # every policy with a model in memory has a reading; the fixture's models are all in memory
    trending = got[("policy_model_mb", "trending", "", "")]
    assert trending.state == OK and trending.value > 0 and "models in memory" in trending.detail
    store = api.app_state.engine.models.loaded()
    for policy in api.app_state.engine.book.policies.values():
        held = any(name in store for name in policy.models)
        assert (("policy_model_mb", policy.id, "", "") in got) == held, policy.id
    # a budget below what the process holds: alarm
    configure(api, max_resident_mb=1)
    assert readings(api, db)[("process_resident_mb", "", "", "")].state == ALARM

    # no link check stored: no data; a stored one is read from the Lab directory
    assert got[("dead_image_share", "", "", "")].state == NO_DATA
    report = {"sampled": 50, "answered": 50, "dead": 5, "generated_at": "2026-12-25T10:00:00+00:00"}
    images.store(report, api.app_state.lab_dir)
    configure(api, max_dead_image_share=0.02, min_image_checks=10)
    dead = readings(api, db)[("dead_image_share", "", "", "")]
    assert dead.state == ALARM and dead.value == 0.1 and dead.samples == 50
    images.store(report | {"dead": 0}, api.app_state.lab_dir)
    assert readings(api, db)[("dead_image_share", "", "", "")].state == OK


def test_metrics_exports_the_monitors_and_refreshes_them_lazily(api, db, monkeypatch):
    configure(api, refresh_seconds=3600)
    calls = []
    real = service.compute

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(service, "compute", counted)
    for _ in range(6):
        new_visitor(api)
        rail(api)  # a recommendation request attaches the collector; it computes nothing
    assert calls == []
    got = scrape(api)
    assert got[("reco_monitor_state", "latency_p95_ms", "trending", "", "")] == 0.0  # ok
    assert got[("reco_monitor_state", "ctr", "trending", SURFACE, "")] == -1.0  # no data
    assert got[("reco_monitor_value", "ctr", "trending", SURFACE, "")] == 0.0
    assert got[("reco_monitor_samples", "ctr", "trending", SURFACE, "")] == 6.0
    assert got[("reco_monitor_refresh_ok",)] == 1.0 and ("reco_monitor_age_seconds",) in got
    for _ in range(5):
        new_visitor(api)
        rail(api)
        scrape(api)
    ok(api.get("/v1/lab/docs/monitors"))
    assert calls == [1]  # one computation, however many scrapes, requests and Lab views
    # a failing computation keeps the last snapshot and says so
    api.app_state.extras[service.CONFIG] = MonitorConfig(min_impressions=5, refresh_seconds=0)

    def broken(*args, **kwargs):
        raise RuntimeError("database gone")

    monkeypatch.setattr(service, "compute", broken)
    got = scrape(api)
    assert got[("reco_monitor_refresh_ok",)] == 0.0
    assert got[("reco_monitor_samples", "ctr", "trending", SURFACE, "")] == 6.0  # the snapshot from before


def scrape(api) -> dict[tuple, float]:
    """GET /metrics, parsed: (name, monitor, policy, surface, experiment) -> value for the monitor
    families, (name,) -> value for unlabelled ones."""
    resp = api.get("/metrics")
    assert resp.status_code == 200, resp.text[:300]
    out: dict[tuple, float] = {}
    for family in text_string_to_metric_families(resp.text):
        for sample in family.samples:
            if not sample.name.startswith("reco_monitor_"):
                continue
            labels = sample.labels
            key = (
                tuple(labels.get(k, "") for k in ("monitor", "policy", "surface", "experiment"))
                if labels
                else ()
            )
            out[(sample.name, *key)] = sample.value
    return out
