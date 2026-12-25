"""Rollout definitions, the canary split and the rollback window (no database, no web framework)."""

from __future__ import annotations

import uuid

import pytest
import yaml

from reco import config
from reco.ops.rollout import (
    HealthWindow,
    Rollback,
    Rollout,
    in_canary,
    load_rollouts,
    parse_rollouts,
    percentile,
    promotion_edit,
)
from reco.serving.policy import SURFACES, load_policies

POLICIES = {"trending", "popular", "similar", "itemknn", "for_you", "complements"}
DEFAULTS = {"home_trending": "trending", "pdp_similar": "similar", "home_for_you": "for_you"}


def book(rollouts: dict, strict: bool = True, **top):
    return parse_rollouts({"rollouts": rollouts, **top}, policies=POLICIES, defaults=DEFAULTS, strict=strict)


def test_a_definition_is_parsed_with_its_defaults():
    b = book({"pdp_similar": {"challenger": "itemknn", "mode": "shadow", "sample": 0.5}})
    r = b.on("pdp_similar")
    assert (r.challenger, r.mode, r.sample, r.share) == ("itemknn", "shadow", 0.5, 0.05)
    assert r.shadow and not r.canary and r.rollback == Rollback()
    assert b.queue_size == 256 and b.active == [r] and b.on("home_trending") is None
    c = book(
        {"home_trending": {"challenger": "popular", "mode": "canary", "share": 0.1, "salt": "s2",
                           "rollback": {"min_requests": 10, "window": 40, "max_error_rate": 0.1, "max_p95_ms": 80}}},
        shadow={"queue_size": 8},
    )  # fmt: skip
    r = c.on("home_trending")
    assert r.canary and (r.share, r.salt) == (0.1, "s2") and c.queue_size == 8
    assert r.rollback == Rollback(min_requests=10, window=40, max_error_rate=0.1, max_p95_ms=80.0)
    assert r.to_json()["rollback"]["window"] == 40


def test_off_is_off_however_yaml_spells_it():
    doc = yaml.safe_load("rollouts:\n  home_trending:\n    challenger: popular\n    mode: off\n")
    assert doc["rollouts"]["home_trending"]["mode"] is False  # YAML 1.1 reads a bare off as false
    b = parse_rollouts(doc, policies=POLICIES, defaults=DEFAULTS)
    assert b.rollouts["home_trending"].mode == "off" and b.on("home_trending") is None and b.active == []
    # an entry without a mode is off as well
    assert book({"home_trending": {"challenger": "popular"}}).active == []


@pytest.mark.parametrize(
    "surface, raw, needle",
    [
        ("nowhere", {"challenger": "popular", "mode": "shadow"}, "unknown surface"),
        ("home_trending", {"challenger": "ghost", "mode": "shadow"}, "unknown policy"),
        ("home_trending", {"mode": "shadow"}, "challenger must name"),
        ("home_trending", {"challenger": "trending", "mode": "canary"}, "already is the champion"),
        ("home_trending", {"challenger": "popular", "mode": "blue-green"}, "mode must be"),
        ("home_trending", {"challenger": "popular", "mode": "canary", "share": 0.0}, "share must be"),
        ("home_trending", {"challenger": "popular", "mode": "canary", "share": 0.8}, "share must be"),
        ("home_trending", {"challenger": "popular", "mode": "shadow", "sample": 0}, "sample must be"),
        ("home_trending", {"challenger": "popular", "mode": "canary", "percent": 5}, "unknown keys"),
        ("home_trending", {"challenger": "popular", "mode": "canary", "salt": "has space"}, "salt"),
        (
            "home_trending",
            {"challenger": "popular", "mode": "canary", "rollback": {"window": 2, "min_requests": 5}},
            "window",
        ),
        (
            "home_trending",
            {"challenger": "popular", "mode": "canary", "rollback": {"max_error_rate": 1.0}},
            "max_error_rate",
        ),
        (
            "home_trending",
            {"challenger": "popular", "mode": "canary", "rollback": {"max_p95_ms": 0}},
            "max_p95_ms",
        ),
        (
            "home_trending",
            {"challenger": "popular", "mode": "canary", "rollback": {"p99": 1}},
            "unknown keys",
        ),
        ("pdp_bundle", {"challenger": "complements", "mode": "shadow"}, "bundle block or a listing"),
        ("listing_recommended", {"challenger": "trending", "mode": "canary"}, "bundle block or a listing"),
    ],
)
def test_a_bad_definition_is_rejected_strictly_and_dropped_tolerantly(surface, raw, needle):
    with pytest.raises(ValueError, match=needle):
        book({surface: raw})
    good = {"pdp_similar": {"challenger": "itemknn", "mode": "shadow"}}
    b = book({surface: raw, **good}, strict=False)
    assert list(b.rollouts) == ["pdp_similar"]  # the good one survives
    assert len(b.problems) == 1 and surface in b.problems[0]


def test_a_broken_file_shape_never_raises_in_tolerant_mode():
    assert parse_rollouts(None).rollouts == {}
    b = parse_rollouts({"rollouts": ["not", "a", "mapping"], "shadow": {"queue_size": 0}}, strict=False)
    assert b.rollouts == {} and len(b.problems) == 2 and b.queue_size == 256
    with pytest.raises(ValueError):
        parse_rollouts({"rollouts": {"home_trending": "popular"}})
    assert load_rollouts(path=config.CONFIGS / "no-such-file.yaml").rollouts == {}


def test_the_shipped_file_is_valid_and_ships_no_canary():
    policies = load_policies()
    defaults = {s: policies.default_for(s) for s in SURFACES}
    b = load_rollouts(policies=set(policies.policies), defaults=defaults, strict=True)
    assert b.problems == []
    assert [r.mode for r in b.active] == ["shadow"]
    assert not any(r.canary for r in b.rollouts.values())


def test_the_canary_split_is_sticky_close_to_its_share_and_only_grows():
    visitors = [uuid.UUID(int=i).hex for i in range(20_000)]
    small = Rollout("home_trending", "popular", "canary", share=0.05, salt="a")
    large = Rollout("home_trending", "popular", "canary", share=0.20, salt="a")
    inside = [in_canary(small, v) for v in visitors]
    assert inside == [in_canary(small, v) for v in visitors]  # a pure function of the visitor
    assert sum(inside) / len(visitors) == pytest.approx(0.05, abs=0.006)
    wider = [in_canary(large, v) for v in visitors]
    assert sum(wider) / len(visitors) == pytest.approx(0.20, abs=0.01)
    assert all(w for w, i in zip(wider, inside, strict=True) if i)  # raising the share moves nobody out
    # another salt or another surface is another draw
    resalted = [
        in_canary(Rollout("home_trending", "popular", "canary", share=0.05, salt="b"), v) for v in visitors
    ]
    elsewhere = [
        in_canary(Rollout("home_for_you", "popular", "canary", share=0.05, salt="a"), v) for v in visitors
    ]
    for other in (resalted, elsewhere):
        both = sum(a and b for a, b in zip(inside, other, strict=True))
        assert both < 0.2 * sum(inside)  # independent draws overlap in about 5% of the canary


def test_percentile_is_nearest_rank():
    values = [float(v) for v in range(1, 101)]
    assert (
        percentile(values, 0.95) == 95.0
        and percentile(values, 0.5) == 50.0
        and percentile(values, 1.0) == 100.0
    )
    assert percentile([7.0], 0.95) == 7.0 and percentile([3.0, 1.0], 0.5) == 1.0
    assert percentile([], 0.95) != percentile([], 0.95)  # NaN


def test_the_window_trips_on_errors_only_after_min_requests():
    window = HealthWindow(Rollback(min_requests=10, window=20, max_error_rate=0.2, max_p95_ms=100.0))
    for _ in range(9):
        assert window.record(True, 5.0) is None  # nine failures in a row: still too few to judge
    assert window.tripped is None
    reason = window.record(True, 5.0)
    assert reason is not None and "error rate 100.0%" in reason and window.tripped == reason
    # once tripped it stays tripped, whatever comes next, and says nothing new
    for _ in range(50):
        assert window.record(False, 1.0) is None
    assert window.tripped == reason
    snap = window.snapshot()
    assert (
        snap["requests"] == 60
        and snap["errors"] == 10
        and snap["in_window"] == 20
        and snap["tripped"] == reason
    )
    window.reset()
    assert window.tripped is None and window.snapshot()["in_window"] == 0
    assert window.snapshot()["requests"] == 60  # the lifetime count survives a reset


def test_the_window_tolerates_errors_under_the_threshold_and_forgets_old_ones():
    window = HealthWindow(Rollback(min_requests=10, window=20, max_error_rate=0.2, max_p95_ms=100.0))
    for i in range(200):  # one failure in ten: 10%, under the 20% limit
        assert window.record(i % 10 == 0, 5.0) is None
    assert window.tripped is None and window.snapshot()["error_rate"] == pytest.approx(0.1)
    for _ in range(4):  # a burst: 4 of the last 20, plus the 2 already there
        window.record(True, 5.0)
    assert window.tripped is not None and "error rate" in window.tripped


def test_the_window_trips_on_latency():
    window = HealthWindow(Rollback(min_requests=20, window=40, max_error_rate=0.5, max_p95_ms=100.0))
    for _ in range(38):
        assert window.record(False, 20.0) is None
    assert window.record(False, 500.0) is None  # one slow request in 39 does not move the p95
    assert window.record(False, 500.0) is None  # 2 of 40: the p95 is still 20 ms
    reason = window.record(False, 500.0)  # 3 of the last 40: the 95th percentile is now a slow one
    assert reason is not None and "p95 latency 500 ms" in reason and "100 ms" in reason


def test_the_window_is_safe_under_concurrent_writers():
    import threading

    window = HealthWindow(Rollback(min_requests=1000, window=1000, max_error_rate=0.9, max_p95_ms=1e9))
    threads = [
        threading.Thread(target=lambda: [window.record(False, 1.0) for _ in range(500)]) for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    snap = window.snapshot()
    assert snap["requests"] == 4000 and snap["in_window"] == 1000 and snap["tripped"] is None


def test_the_promotion_edit_names_both_files_and_changes_nothing():
    text = promotion_edit("pdp_similar", "similar", "rp3beta")
    assert "-  pdp_similar: similar" in text and "+  pdp_similar: rp3beta" in text
    assert "configs/policies.yaml" in text and "configs/rollout.yaml" in text
