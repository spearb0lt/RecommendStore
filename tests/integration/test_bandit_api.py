"""The live policy-selection bandit in the request path: the draw and its logged probability, who
gets one, how rewards are settled, and the live section of the Lab document. Every test installs
its own selector book, so nothing here depends on what configs/bandits.yaml is running."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest
from recoapi.models import BanditState, Impression
from recoapi.services import bandit as service
from recoapi.services import experiments as experiments_service
from sqlalchemy import select

from reco.bandits import live
from reco.bandits.config import parse_selectors
from reco.experiments.config import parse_experiments

ARMS = ["trending", "popular"]


def ok(resp, status: int = 200):
    assert resp.status_code == status, f"{resp.status_code}: {resp.text[:400]}"
    return resp.json()


def install(api, **over):
    """Give the running app this selector (what a restart with a new YAML file would do)."""
    state = api.app_state
    sel = {
        "surface": "home_trending", "arms": ARMS, "status": "running", "floor": 0.05,
        "window_minutes": 0, "refresh_seconds": 0,
    }  # fmt: skip
    book = parse_selectors(
        {"policy_selection": {"rail": sel | over}}, policies=set(state.engine.book.policies)
    )
    state.extras[service.BOOK] = book
    state.extras.pop(service.CACHE, None)
    return book.get("rail")


def new_visitor(api) -> str:
    api.cookies.clear()
    return ok(api.get("/v1/session"))["visitor_id"]


def rail(api, surface: str = "home_trending", **params):
    return ok(api.get("/v1/recommendations", params={"surface": surface, **params}))


def click(api, res, position: int = 0):
    item = res["items"][position]["item"]["id"]
    body = {
        "events": [{"type": "click", "item_id": item, "request_id": res["request_id"], "position": position}]
    }
    return ok(api.post("/v1/events", json=body), 202)


def later(minutes: float = 1.0) -> datetime:
    return datetime.now(UTC) + timedelta(minutes=minutes)


def test_the_draw_serves_its_arm_and_is_logged_with_the_probability_it_was_drawn_with(api, db):
    install(api)
    served = set()
    for _ in range(24):
        new_visitor(api)
        res = rail(api)
        imp = db.get(Impression, res["request_id"])
        tag = imp.context_snapshot["bandit"]
        assert tag["id"] == "rail" and tag["arm"] in ARMS and tag["algorithm"] == "thompson"
        assert res["policy"]["id"] == imp.policy_id == imp.requested_policy == tag["arm"]
        assert tag["propensity"] == tag["probabilities"][tag["arm"]]
        assert sum(tag["probabilities"].values()) == pytest.approx(1.0)
        assert min(tag["probabilities"].values()) >= 0.05 - 1e-9  # no arm is ever impossible
        assert all(0 < row["propensity"] <= 1 for row in imp.slate)  # the slate is still a logged draw
        served.add(tag["arm"])
    assert served == set(ARMS)  # a fresh bandit serves both arms about equally
    # a surface no selector owns is untouched
    other = rail(api, "home_new")
    if other["items"]:
        assert "bandit" not in db.get(Impression, other["request_id"]).context_snapshot


def test_rewards_are_settled_once_and_move_the_probabilities(api, db):
    sel = install(api, refresh_seconds=3600)  # the request path does not settle during this test
    state = api.app_state
    pulls = {arm: 0 for arm in ARMS}
    clicks = 0
    for _ in range(60):
        new_visitor(api)
        res = rail(api)
        arm = db.get(Impression, res["request_id"]).context_snapshot["bandit"]["arm"]
        pulls[arm] += 1
        if arm == "popular":  # only one arm is ever rewarded
            click(api, res)
            clicks += 1
    assert min(pulls.values()) >= 10
    after = service.settle(state, sel, now=later())
    assert {arm: after["arms"][arm]["pulls"] for arm in ARMS} == pulls
    assert after["arms"]["popular"]["s"] == pytest.approx(clicks) and after["arms"]["popular"]["f"] == 0.0
    assert after["arms"]["trending"]["s"] == 0.0 and after["arms"]["trending"]["f"] == pytest.approx(
        pulls["trending"]
    )
    probs = live.probabilities(after, sel.floor)
    assert probs["popular"] == pytest.approx(0.95, abs=0.01) and probs["trending"] == pytest.approx(
        0.05, abs=0.01
    )
    # the state is stored, one row per arm, and the same window is never counted twice
    db.expire_all()
    rows = {r.arm: r for r in db.scalars(select(BanditState).where(BanditState.policy_id == "rail"))}
    assert {arm: rows[arm].pulls for arm in ARMS} == pulls and rows["popular"].params["cursor"]
    again = service.settle(state, sel, now=later(2))
    assert {arm: again["arms"][arm]["pulls"] for arm in ARMS} == pulls
    assert service.load(db, sel)["arms"] == again["arms"]
    # the serving process picks the new state up at its next refresh, and then mostly serves the winner
    state.extras.pop(service.CACHE, None)
    arms = []
    for _ in range(40):
        new_visitor(api)
        arms.append(db.get(Impression, rail(api)["request_id"]).context_snapshot["bandit"])
    assert arms[0]["updates"] == 60 and arms[0]["probabilities"]["popular"] > 0.9
    assert sum(a["arm"] == "popular" for a in arms) >= 30


def test_an_impression_waits_for_its_window_before_it_counts(api, db):
    sel = install(api, window_minutes=30, refresh_seconds=3600)
    new_visitor(api)
    click(api, rail(api))
    state = api.app_state
    early = service.settle(state, sel, now=later(5))
    assert sum(a["pulls"] for a in early["arms"].values()) == 0  # the shopper may still click
    done = service.settle(state, sel, now=later(31))
    assert sum(a["pulls"] for a in done["arms"].values()) == 1
    assert sum(a["s"] for a in done["arms"].values()) == pytest.approx(1.0)


def test_an_impression_stamped_exactly_at_a_cutoff_is_counted_once(api, db):
    """Consecutive runs cover half-open intervals: the row on the boundary belongs to the later run.
    (With `ts > cursor` it belonged to neither, and a request that settled and logged its impression
    within one tick of the clock lost that impression.)"""
    sel = install(api, refresh_seconds=3600)
    requests = []
    for _ in range(2):
        new_visitor(api)
        requests.append(rail(api)["request_id"])
    edge = datetime.now(UTC) + timedelta(minutes=10)
    db.get(Impression, requests[0]).ts = edge - timedelta(seconds=1)
    db.get(Impression, requests[1]).ts = edge
    db.commit()
    state = api.app_state

    def pulls(now: datetime) -> int:
        return sum(a["pulls"] for a in service.settle(state, sel, now=now)["arms"].values())

    at = edge + service.IN_FLIGHT  # the cutoff of this run is exactly `edge`
    assert pulls(at) == 1
    assert pulls(at) == 1  # the same run again: nothing new
    assert pulls(at + timedelta(minutes=1)) == 2
    assert pulls(at + timedelta(minutes=2)) == 2


def test_no_cutoff_comes_closer_to_the_present_than_a_request_takes_to_commit(api, db):
    sel = install(api, refresh_seconds=3600)  # attribution window 0
    new_visitor(api)
    rail(api)
    state = api.app_state
    now = datetime.now(UTC)
    assert sum(a["pulls"] for a in service.settle(state, sel, now=now)["arms"].values()) == 0
    done = service.settle(state, sel, now=now + 2 * service.IN_FLIGHT)
    assert sum(a["pulls"] for a in done["arms"].values()) == 1


def test_a_discount_forgets_old_evidence(api, db):
    sel = install(api, half_life_updates=5, refresh_seconds=3600)
    for _ in range(20):
        new_visitor(api)
        rail(api)
    after = service.settle(api.app_state, sel, now=later())
    weight = sum(a["s"] + a["f"] for a in after["arms"].values())
    assert sum(a["pulls"] for a in after["arms"].values()) == 20
    assert weight < 8.0  # 20 observations with a half-life of 5 weigh about 6.7, not 20


def test_an_explicit_policy_an_experiment_and_a_crawler_get_no_draw(api, db):
    install(api)
    state = api.app_state
    # a crawler is served the default and teaches the bandit nothing
    api.cookies.clear()
    res = ok(
        api.get(
            "/v1/recommendations",
            params={"surface": "home_trending"},
            headers={"user-agent": "Googlebot/2.1"},
        )
    )
    assert res["policy"]["id"] == "trending"
    assert "bandit" not in db.get(Impression, res["request_id"]).context_snapshot
    # a Lab override wins
    new_visitor(api)
    ok(api.put("/v1/lab/state", json={"enabled": True, "overrides": {"home_trending": "random"}}))
    res = rail(api)
    assert (
        res["policy"]["id"] == "random"
        and "bandit" not in db.get(Impression, res["request_id"]).context_snapshot
    )
    # a running experiment on the same surface takes it over
    exp = {
        "name": "Trending against popular", "surfaces": ["home_trending"], "status": "running", "salt": "t1",
        "variants": [{"name": "control", "policy": "trending"}, {"name": "treatment", "policy": "popular"}],
    }  # fmt: skip
    state.extras[experiments_service.BOOK] = parse_experiments(
        {"experiments": {"trend_test": exp}}, policies=set(state.engine.book.policies)
    )
    state.extras.pop(experiments_service.SYNCED, None)
    new_visitor(api)
    res = rail(api)
    imp = db.get(Impression, res["request_id"])
    assert imp.experiment_id == "trend_test" and "bandit" not in imp.context_snapshot
    # none of the three is counted
    after = service.settle(state, service.book(state).get("rail"), now=later())
    assert sum(a["pulls"] for a in after["arms"].values()) == 0


def test_a_selector_that_is_off_changes_nothing_and_a_failed_settle_does_not_fail_the_request(
    api, db, monkeypatch
):
    install(api, status="off")
    new_visitor(api)
    res = rail(api)
    assert (
        res["policy"]["id"] == "trending"
        and "bandit" not in db.get(Impression, res["request_id"]).context_snapshot
    )
    # settling fails (say, the database refuses the lock): the request is still served, from the prior
    install(api)

    def broken(*args, **kwargs):
        raise RuntimeError("no lock")

    monkeypatch.setattr(service, "settle", broken)
    new_visitor(api)
    res = rail(api)
    tag = db.get(Impression, res["request_id"]).context_snapshot["bandit"]
    assert res["policy"]["id"] == tag["arm"] and tag["updates"] == 0
    assert tag["probabilities"] == pytest.approx({"trending": 0.5, "popular": 0.5}, abs=0.03)


def test_the_lab_document_gets_a_live_section(api, db, tmp_path):
    sel = install(api, refresh_seconds=3600)
    stored = {
        "kind": "bandits",
        "generated_at": "2026-12-25T00:00:00Z",
        "data": {"title": "Bandits", "sections": []},
    }
    (api.app_state.lab_dir / "bandits.json").write_text(json.dumps(stored), encoding="utf-8", newline="\n")
    for _ in range(6):
        new_visitor(api)
        click(api, rail(api))
    service.settle(api.app_state, sel, now=later())
    doc = ok(api.get("/v1/lab/docs/bandits"))["data"]
    section = doc["sections"][-1]
    assert section["id"] == "live" and "illustrative" in section["title"]
    table = next(b for b in section["blocks"] if b["type"] == "table")
    assert [r["name"].rsplit(" (", 1)[1] for r in table["rows"]] == ["trending)", "popular)"]
    assert sum(r["pulls"] for r in table["rows"]) == 6
    assert sum(r["probability"] for r in table["rows"]) == pytest.approx(1.0)
    for row in table["rows"]:
        assert 0.0 <= row["mean"]["ci_low"] <= row["mean"]["value"] <= row["mean"]["ci_high"] <= 1.0
    # with no selector running the stored document is served as it is
    install(api, status="off")
    assert ok(api.get("/v1/lab/docs/bandits"))["data"]["sections"] == []
