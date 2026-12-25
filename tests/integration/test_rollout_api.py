"""Champion / challenger in the request path: shadow logging, the sticky canary and its tag, the
automatic rollback, and who is left alone. Every test installs its own rollout book, so nothing
here depends on what configs/rollout.yaml ships (one test reads the shipped file on purpose)."""

from __future__ import annotations

import threading
import time

import pytest
from prometheus_client import REGISTRY
from recoapi.models import Impression, ShadowEvent
from recoapi.services import bandit as bandit_service
from recoapi.services import experiments as experiments_service
from recoapi.services import rollout as service
from sqlalchemy import func, select

from reco.bandits.config import parse_selectors
from reco.experiments.config import parse_experiments
from reco.ops.rollout import in_canary, parse_rollouts

SURFACE = "home_trending"  # champion: trending
CHALLENGER = "popular"


def ok(resp, status: int = 200):
    assert resp.status_code == status, f"{resp.status_code}: {resp.text[:400]}"
    return resp.json()


@pytest.fixture(autouse=True)
def _stop_the_shadow_worker(api):
    yield
    service.shutdown(api.app_state)


def install(
    api, mode: str, surface: str = SURFACE, challenger: str = CHALLENGER, queue_size: int = 256, **over
):
    """Give the running app this rollout (what a restart with a new YAML file would do)."""
    state = api.app_state
    book = parse_rollouts(
        {
            "shadow": {"queue_size": queue_size},
            "rollouts": {surface: {"challenger": challenger, "mode": mode, **over}},
        },
        policies=set(state.engine.book.policies),
        defaults=service.champions(state),
    )
    service.shutdown(state)
    state.extras[service.BOOK] = book
    state.extras.pop(service.HEALTH, None)
    return book.rollouts[surface]


def new_visitor(api) -> str:
    api.cookies.clear()
    return ok(api.get("/v1/session"))["visitor_id"]


def rail(api, surface: str = SURFACE, **params):
    return ok(api.get("/v1/recommendations", params={"surface": surface, **params}))


def shadow_rows(db, api) -> list[ShadowEvent]:
    assert service.drain(api.app_state)
    db.expire_all()
    return list(db.scalars(select(ShadowEvent).order_by(ShadowEvent.id)))


def failing(engine, policy: str):
    """The engine with one policy that always raises: an injected broken challenger."""
    real = engine.recommend

    def recommend(ctx):
        if ctx.policy_id == policy:
            raise RuntimeError("the challenger is broken")
        return real(ctx)

    return recommend


# ------------------------------------------------------------------ shadow


def test_a_shadow_logs_the_challenger_slate_and_the_shopper_sees_only_the_champion(api, db):
    install(api, "shadow")
    new_visitor(api)
    res = rail(api)
    assert res["policy"]["id"] == "trending"  # the champion served
    shown = [r["item"]["id"] for r in res["items"]]
    rows = shadow_rows(db, api)
    assert len(rows) == 1
    row = rows[0]
    assert row.live_request_id == res["request_id"] and row.surface == SURFACE
    assert (row.champion_policy, row.challenger_policy, row.served_by) == ("trending", CHALLENGER, CHALLENGER)
    assert row.error is None and row.is_simulated is False and row.latency_ms > 0
    assert row.k == len(shown) and len(row.slate) == len(shown)
    # the challenger's slate went through the exploration layer: every position has a propensity
    assert [r["position"] for r in row.slate] == list(range(len(shown)))
    assert all(0 < r["propensity"] <= 1 for r in row.slate) and all("score" in r for r in row.slate)
    assert row.exploration["epsilon"] > 0 and row.rng_seed > 0
    items = [r["item"] for r in row.slate]
    assert row.overlap_at_k == pytest.approx(len(set(shown) & set(items)) / len(shown))
    # the live impression is the champion's and carries no rollout tag
    imp = db.get(Impression, res["request_id"])
    assert imp.policy_id == "trending" and "rollout" not in imp.context_snapshot
    # a surface without a rollout is not shadowed
    other = rail(api, "home_new")
    assert all(r.live_request_id != other["request_id"] for r in shadow_rows(db, api))


def test_a_shadow_copies_only_requests_served_by_the_plain_default(api, db):
    install(api, "shadow")
    state = api.app_state
    # a crawler
    api.cookies.clear()
    ok(api.get("/v1/recommendations", params={"surface": SURFACE}, headers={"user-agent": "Googlebot/2.1"}))
    # an explicit policy from the Lab
    new_visitor(api)
    ok(api.put("/v1/lab/state", json={"enabled": True, "overrides": {SURFACE: "random"}}))
    assert rail(api)["policy"]["id"] == "random"
    # a running experiment
    exp = {
        "name": "Trending against popular", "surfaces": [SURFACE], "status": "running", "salt": "t1",
        "variants": [{"name": "control", "policy": "trending"}, {"name": "treatment", "policy": "popular"}],
    }  # fmt: skip
    state.extras[experiments_service.BOOK] = parse_experiments(
        {"experiments": {"trend_test": exp}}, policies=set(state.engine.book.policies)
    )
    state.extras.pop(experiments_service.SYNCED, None)
    new_visitor(api)
    assert db.get(Impression, rail(api)["request_id"]).experiment_id == "trend_test"
    state.extras[experiments_service.BOOK] = parse_experiments({"experiments": {}})
    # a bandit
    sel = {"surface": SURFACE, "arms": ["trending", "popular"], "status": "running", "refresh_seconds": 0}
    state.extras[bandit_service.BOOK] = parse_selectors(
        {"policy_selection": {"rail": sel}}, policies=set(state.engine.book.policies)
    )
    new_visitor(api)
    assert "bandit" in db.get(Impression, rail(api)["request_id"]).context_snapshot
    assert shadow_rows(db, api) == []


def test_a_full_queue_drops_shadow_requests_and_never_holds_a_response(api, db, monkeypatch):
    install(api, "shadow", queue_size=1)
    release = threading.Event()
    real = service.score_shadow

    def slow(state, job):
        release.wait(10)  # the worker is stuck: the queue fills behind it
        real(state, job)

    monkeypatch.setattr(service, "score_shadow", slow)
    t0 = time.perf_counter()
    for _ in range(8):
        new_visitor(api)
        assert rail(api)["policy"]["id"] == "trending"
    elapsed = time.perf_counter() - t0
    found = service.worker(api.app_state, create=False)
    snap = found.snapshot()
    assert snap["offered"] == 8 and snap["dropped"] >= 6  # one being scored, one waiting, the rest dropped
    assert elapsed < 5  # nothing waited for the stuck worker (it would hold each request for 10 s)
    release.set()
    rows = shadow_rows(db, api)
    assert len(rows) == snap["offered"] - snap["dropped"]
    assert (
        REGISTRY.get_sample_value("reco_shadow_requests_total", {"surface": SURFACE, "outcome": "dropped"})
        >= 6
    )


def test_a_challenger_that_raises_in_shadow_is_logged_and_the_response_is_untouched(api, db, monkeypatch):
    install(api, "shadow")
    engine = api.app_state.engine
    monkeypatch.setattr(engine, "recommend", failing(engine, CHALLENGER))
    new_visitor(api)
    res = rail(api)
    assert res["policy"]["id"] == "trending" and res["items"]
    (row,) = shadow_rows(db, api)
    assert row.error == "RuntimeError" and row.slate == [] and row.overlap_at_k is None
    health = service.shadow_health(db, row.ts.replace(year=row.ts.year - 1))
    assert health[SURFACE]["n"] == 1 and health[SURFACE]["error_rate"] == 1.0


def test_the_shipped_file_has_one_shadow_and_no_canary(api, db):
    state = api.app_state
    state.extras.pop(service.BOOK, None)  # read configs/rollout.yaml, as the production app does
    book = service.book(state)
    assert book.problems == []
    active = book.active
    assert [r.mode for r in active] == ["shadow"]
    assert not any(r.canary for r in book.rollouts.values())
    shadowed = active[0]
    assert shadowed.challenger != service.champions(state)[shadowed.surface]
    # and it works end to end on its surface
    new_visitor(api)
    params = {"item_id": 5} if shadowed.surface.startswith(("pdp", "atc")) else {}
    res = rail(api, shadowed.surface, **params)
    rows = shadow_rows(db, api)
    assert bool(rows) == bool(res["items"])
    if rows:
        assert (
            rows[0].challenger_policy == shadowed.challenger and rows[0].live_request_id == res["request_id"]
        )


# ------------------------------------------------------------------ canary


def test_a_canary_is_sticky_tagged_and_served_by_the_challenger(api, db):
    rollout = install(api, "canary", share=0.5, salt="s1")
    arms: dict[str, int] = {"challenger": 0, "champion": 0}
    for _ in range(40):
        visitor = new_visitor(api)
        first, second = rail(api), rail(api)
        tags = [db.get(Impression, r["request_id"]).context_snapshot["rollout"] for r in (first, second)]
        assert tags[0]["arm"] == tags[1]["arm"]  # the same side on every request
        tag = tags[0]
        assert tag["arm"] == ("challenger" if in_canary(rollout, visitor) else "champion")
        assert (tag["surface"], tag["mode"], tag["challenger"], tag["share"]) == (
            SURFACE,
            "canary",
            CHALLENGER,
            0.5,
        )
        expected = CHALLENGER if tag["arm"] == "challenger" else "trending"
        assert first["policy"]["id"] == second["policy"]["id"] == expected and tag["outcome"] == "served"
        imp = db.get(Impression, first["request_id"])
        assert imp.policy_id == expected and all(0 < r["propensity"] <= 1 for r in imp.slate)
        arms[tag["arm"]] += 1
    assert min(arms.values()) >= 8  # a 50% canary over 40 visitors
    assert service.status(api.app_state)[0]["state"] == "canary running"
    assert db.scalar(select(func.count()).select_from(ShadowEvent)) == 0  # a canary is not a shadow


def test_a_failing_challenger_rolls_the_canary_back_and_it_stays_off_until_reset(
    api, db, monkeypatch, caplog
):
    rollout = install(
        api, "canary", share=0.5, rollback={"min_requests": 5, "window": 10, "max_error_rate": 0.2}
    )
    state = api.app_state
    monkeypatch.setattr(state.engine, "recommend", failing(state.engine, CHALLENGER))
    failed = 0
    with caplog.at_level("WARNING", logger="recoapi.rollout"):
        for _ in range(200):
            visitor = new_visitor(api)
            res = rail(api)
            # whatever happens to the challenger, the shopper is served, by the champion
            assert res["policy"]["id"] == "trending" and res["items"]
            tag = db.get(Impression, res["request_id"]).context_snapshot.get("rollout")
            if in_canary(rollout, visitor) and tag is not None:
                assert tag["arm"] == "challenger" and tag["outcome"] == "failed"
                failed += 1
            if service.health(state, rollout).tripped:
                break
    assert failed == 5  # tripped at min_requests, on the request that crossed it
    window = service.health(state, rollout)
    assert "error rate 100.0%" in window.tripped
    assert any("canary rolled back" in r.message for r in caplog.records)
    assert REGISTRY.get_sample_value("reco_canary_state", {"surface": SURFACE}) == service.CANARY_ROLLED_BACK
    assert service.status(state)[0]["state"] == "rolled back"
    # off for everyone: no tag, the champion serves, the broken challenger is never asked again
    for _ in range(20):
        new_visitor(api)
        res = rail(api)
        assert res["policy"]["id"] == "trending"
        assert "rollout" not in db.get(Impression, res["request_id"]).context_snapshot
    assert window.snapshot()["requests"] == 5
    # the Lab says so, and the monitor is in alarm
    doc = ok(api.get("/v1/lab/docs/monitors"))["data"]
    section = next(s for s in doc["sections"] if s["id"] == "rollout")
    assert any(b["type"] == "note" and "rolled back" in b["text"] for b in section["blocks"])
    table = next(b for b in section["blocks"] if b["type"] == "table")
    assert table["rows"][0]["state"] == "rolled back" and "Rolled back" in table["rows"][0]["detail"]
    # an explicit reset turns it on again
    assert service.reset(state) == [SURFACE]
    assert REGISTRY.get_sample_value("reco_canary_state", {"surface": SURFACE}) == service.CANARY_RUNNING
    monkeypatch.undo()  # the challenger is repaired
    seen = set()
    for _ in range(30):
        new_visitor(api)
        seen.add(db.get(Impression, rail(api)["request_id"]).context_snapshot["rollout"]["arm"])
    assert seen == {"challenger", "champion"}


def test_a_slow_challenger_rolls_the_canary_back(api, db):
    rollout = install(
        api, "canary", share=0.5, rollback={"min_requests": 3, "window": 5, "max_p95_ms": 0.000001}
    )
    state = api.app_state
    for _ in range(100):
        new_visitor(api)
        rail(api)
        if service.health(state, rollout).tripped:
            break
    assert "p95 latency" in service.health(state, rollout).tripped
    assert service.plan(state, _Visitor("f" * 32), SURFACE) is None


def test_explicit_policy_experiment_and_bandit_come_before_a_canary_and_crawlers_take_no_part(api, db):
    install(api, "canary", share=0.5)
    state = api.app_state

    def tag_of(res):
        return db.get(Impression, res["request_id"]).context_snapshot.get("rollout")

    # a crawler gets the champion and no tag
    api.cookies.clear()
    res = ok(
        api.get("/v1/recommendations", params={"surface": SURFACE}, headers={"user-agent": "Googlebot/2.1"})
    )
    assert res["policy"]["id"] == "trending" and tag_of(res) is None
    # an explicit policy from the Lab wins
    new_visitor(api)
    ok(api.put("/v1/lab/state", json={"enabled": True, "overrides": {SURFACE: "random"}}))
    res = rail(api)
    assert res["policy"]["id"] == "random" and tag_of(res) is None
    # a bandit on the surface decides before the canary
    sel = {"surface": SURFACE, "arms": ["trending", "random"], "status": "running", "refresh_seconds": 0}
    state.extras[bandit_service.BOOK] = parse_selectors(
        {"policy_selection": {"rail": sel}}, policies=set(state.engine.book.policies)
    )
    for _ in range(10):
        new_visitor(api)
        res = rail(api)
        snapshot = db.get(Impression, res["request_id"]).context_snapshot
        assert "bandit" in snapshot and "rollout" not in snapshot
    # and a running experiment decides before both
    exp = {
        "name": "Trending against popular", "surfaces": [SURFACE], "status": "running", "salt": "t1",
        "variants": [{"name": "control", "policy": "trending"}, {"name": "treatment", "policy": "popular"}],
    }  # fmt: skip
    state.extras[experiments_service.BOOK] = parse_experiments(
        {"experiments": {"trend_test": exp}}, policies=set(state.engine.book.policies)
    )
    state.extras.pop(experiments_service.SYNCED, None)
    for _ in range(10):
        new_visitor(api)
        res = rail(api)
        imp = db.get(Impression, res["request_id"])
        assert imp.experiment_id == "trend_test"
        assert "rollout" not in imp.context_snapshot and "bandit" not in imp.context_snapshot
    # nothing above was counted against the canary
    assert not (state.extras.get(service.HEALTH) or {})


class _User:
    is_simulated = False

    def __init__(self, visitor_id: str) -> None:
        self.id = visitor_id


class _Visitor:
    """A stand-in for recoapi.deps.Visitor: enough for `plan`."""

    is_bot = False
    is_internal = False

    def __init__(self, visitor_id: str) -> None:
        self.user = _User(visitor_id)
        self.id = visitor_id


def test_a_profile_that_withholds_models_drops_the_definitions_that_need_them(api, monkeypatch):
    """The shipped experiment, bandit and rollout files are written for every model. A gateway
    under the `live` profile must not let them send traffic to a policy that cannot serve there:
    the bandit on the home feed would otherwise replace the compact pipeline, the profile's own
    choice, with arms that have lost their ranker."""
    from recoapi.services import bandit as bandit_service
    from recoapi.services import experiments as experiments_service
    from recoapi.services import rollout as rollout_service

    from reco.serving.policy import load_policies

    state = api.app_state
    services = (bandit_service, experiments_service, rollout_service)

    def books(profile):
        monkeypatch.setattr(state.engine, "book", load_policies(profile=profile))
        for svc in services:
            monkeypatch.delitem(state.extras, svc.BOOK, raising=False)
        found = [svc.book(state) for svc in services]
        for svc in services:  # leave nothing of this profile behind for the next call
            state.extras.pop(svc.BOOK, None)
        return found

    selectors, experiments, rollouts = books(None)
    full = (set(selectors.selectors), set(experiments.experiments), set(rollouts.rollouts))
    assert all(full) and not selectors.problems + experiments.problems + rollouts.problems

    selectors, experiments, rollouts = books("live")
    live = state.engine.book
    assert live.published is not None
    dropped = [p for b in (selectors, experiments, rollouts) for p in b.problems]
    assert dropped and all("does not publish" in p for p in dropped)
    # the home-feed bandit is one of them: its arms are the full pipelines
    assert selectors.running_on("home_for_you") is None and set(selectors.selectors) < full[0]
    # what is left sends traffic only to policies the profile can serve as defined
    for sel in selectors.selectors.values():
        assert live.not_routable(sel.arms, [sel.surface]) is None
    for exp in experiments.experiments.values():
        assert live.not_routable([v.policy for v in exp.variants], exp.surfaces) is None
    for surface, rollout in rollouts.rollouts.items():
        assert live.not_routable([rollout.challenger], [surface]) is None
    # and something is left: the profile does not switch experimentation off wholesale
    assert experiments.experiments and rollouts.rollouts
