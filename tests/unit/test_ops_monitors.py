"""The monitors' formulas and their three states, on hand-made aggregates (no database)."""

from __future__ import annotations

import numpy as np
import pytest

from reco.ops import monitors as m
from reco.ops.monitors import ALARM, NO_DATA, OK, Accumulator, MonitorConfig

N_ITEMS = 100
POP = m.popularity_percentiles(np.arange(N_ITEMS))  # item 99 is the most popular
COLD = np.arange(N_ITEMS) < 5  # items 0 to 4 are cold


def slate(items, propensity: float = 0.5):
    return [{"item": int(i), "position": pos, "propensity": propensity} for pos, i in enumerate(items)]


def by_key(readings):
    return {(r.monitor, r.policy, r.surface, r.experiment): r for r in readings}


def test_kish_effective_sample_size():
    assert m.kish_ess([1.0] * 50) == pytest.approx(50.0)  # equal weights: every observation counts
    assert m.kish_ess([3.0] * 50) == pytest.approx(50.0)  # scale does not matter
    assert m.kish_ess([1000.0] + [1.0] * 49) == pytest.approx(1049.0**2 / (1000.0**2 + 49.0))  # about 1.1
    assert m.kish_ess([1000.0] + [1.0] * 49) < 1.2
    assert m.kish_ess([]) == 0.0 and m.kish_ess([0.0, 0.0]) == 0.0
    assert m.kish_ess([1.0, 2.0, 3.0]) == pytest.approx(36.0 / 14.0)


def test_popularity_percentiles_rank_the_catalog():
    pct = m.popularity_percentiles(np.array([0, 5, 5, 100]))
    assert pct[0] == 0.0 and pct[3] == 1.0 and pct[1] == pct[2] == pytest.approx(0.5)  # ties share a rank
    assert m.popularity_percentiles(np.array([7])).tolist() == [1.0]


def test_serving_and_exposure_monitors_per_policy():
    cfg = MonitorConfig(min_impressions=10, max_latency_p95_ms=50, max_fallback_rate=0.2, min_coverage=0.05,
                        max_popularity_percentile=0.9, head_exempt=("popular",))  # fmt: skip
    acc = Accumulator(POP, COLD)
    rng = np.random.default_rng(0)
    for i in range(40):
        acc.impression("broad", "rail", slate(rng.choice(N_ITEMS, 5, replace=False)), False, 10.0)
        acc.impression("head", "rail", slate([99, 98, 97, 96, 95]), i < 20, 10.0 if i < 30 else 80.0)
        acc.impression("popular", "rail", slate([99, 98, 97, 96, 95]), False, 10.0)
    for _ in range(3):
        acc.impression("rare", "rail", slate([1, 2, 3]), False, 10.0)
    got = by_key(m.evaluate(acc, cfg))
    assert got[("latency_p95_ms", "broad", "", "")].state == OK
    slow = got[("latency_p95_ms", "head", "", "")]
    assert slow.state == ALARM and slow.value == 80.0 and slow.samples == 40
    assert got[("fallback_rate", "broad", "", "")].value == 0.0
    assert (
        got[("fallback_rate", "head", "", "")].state == ALARM
        and got[("fallback_rate", "head", "", "")].value == 0.5
    )
    wide = got[("coverage", "broad", "", "")]
    assert wide.state == OK and wide.value > 0.5
    narrow = got[("coverage", "head", "", "")]
    assert narrow.state == OK and narrow.value == pytest.approx(0.05)  # five items of a hundred, at the limit
    assert got[("popularity_percentile", "head", "", "")].state == ALARM  # the five most popular items
    assert got[("popularity_percentile", "head", "", "")].value == pytest.approx(
        np.mean(POP[[99, 98, 97, 96, 95]])
    )
    assert got[("popularity_percentile", "broad", "", "")].state == OK
    # a head baseline is exempt from the two exposure monitors, not from the serving ones
    assert ("coverage", "popular", "", "") not in got and ("latency_p95_ms", "popular", "", "") in got
    # three impressions are not enough to judge anything
    for name in ("latency_p95_ms", "fallback_rate", "coverage", "popularity_percentile"):
        assert got[(name, "rare", "", "")].state == NO_DATA, name


def test_the_cold_item_share_alarms_when_it_falls_to_zero():
    cfg = MonitorConfig(min_impressions=10)
    acc = Accumulator(POP, COLD)
    for _ in range(20):
        acc.impression("p", "rail", slate([50, 60, 70, 2]), False, 1.0)  # one cold item in four slots
    cold = by_key(m.evaluate(acc, cfg))[("cold_item_share", "", "", "")]
    assert cold.state == OK and cold.value == pytest.approx(0.25) and cold.samples == 20
    acc = Accumulator(POP, COLD)
    for _ in range(20):
        acc.impression("p", "rail", slate([50, 60, 70, 80]), False, 1.0)
    cold = by_key(m.evaluate(acc, cfg))[("cold_item_share", "", "", "")]
    assert cold.state == ALARM and cold.value == 0.0
    assert by_key(m.evaluate(Accumulator(POP, COLD), cfg))[("cold_item_share", "", "", "")].state == NO_DATA


def test_click_through_alarms_on_a_drop_against_the_previous_window():
    cfg = MonitorConfig(min_impressions=50, max_ctr_drop=0.5, max_atc_drop=0.5)

    def reading(now, before, monitor="ctr"):
        acc = Accumulator(POP, COLD)
        acc.count("p", "rail", now[1])
        acc.count("p", "rail", before[1], previous=True)
        event = "click" if monitor == "ctr" else "add_to_cart"
        acc.outcomes("p", "rail", event, now[0])
        acc.outcomes("p", "rail", event, before[0], previous=True)
        acc.outcomes("p", "rail", "dwell", 999)  # other events are ignored
        return by_key(m.evaluate(acc, cfg))[(monitor, "p", "rail", "")]

    held = reading((18, 200), (20, 200))
    assert held.state == OK and held.value == pytest.approx(0.09)
    assert reading((9, 200), (20, 200)).state == ALARM  # 4.5% against 10%: a 55% drop
    assert reading((10, 200), (20, 200)).state == OK  # exactly 50% is at the limit, not over it
    assert reading((30, 200), (20, 200)).state == OK  # a rise is never an alarm
    assert reading((2, 200), (20, 200), "atc_rate").state == ALARM
    assert reading((1, 20), (20, 200)).state == NO_DATA  # too few impressions now
    assert reading((9, 200), (2, 20)).state == NO_DATA  # nothing solid to compare with
    assert reading((0, 200), (0, 200)).state == NO_DATA  # a rate that was already zero cannot drop


def test_propensity_monitors():
    cfg = MonitorConfig(min_impressions=10, min_propensity=1e-3, min_ess_ratio=0.5)
    acc = Accumulator(POP, COLD)
    for i in range(20):
        acc.impression("even", "rail", slate([1, 2, 3], propensity=0.25), False, 1.0)
        rows = slate([1, 2, 3], propensity=0.5)
        rows[0]["propensity"] = 1e-4 if i == 0 else 0.5  # one near-impossible draw at position 0
        acc.impression("spiky", "rail", rows, False, 1.0)
        rows = slate([1, 2, 3], propensity=0.5)
        rows[2]["propensity"] = None  # not sampled (the tail of a listing): carries no propensity
        acc.impression("partial", "rail", rows, False, 1.0)
    got = by_key(m.evaluate(acc, cfg))
    assert got[("min_propensity", "even", "rail", "")].value == 0.25
    assert got[("ess_ratio", "even", "rail", "")].value == pytest.approx(1.0)
    spiky = got[("ess_ratio", "spiky", "rail", "")]
    weights = [1e4] + [2.0] * 19
    assert spiky.value == pytest.approx(m.kish_ess(weights) / 20) and spiky.state == ALARM
    assert got[("min_propensity", "spiky", "rail", "")].state == ALARM
    assert got[("min_propensity", "partial", "rail", "")].value == 0.5  # the unsampled slot is skipped
    # an interleaved impression has no propensities at all: nothing to judge
    acc = Accumulator(POP, COLD)
    for _ in range(20):
        acc.impression("mixed", "rail", [{"item": 1, "position": 0, "propensity": None}], False, 1.0)
    got = by_key(m.evaluate(acc, cfg))
    assert got[("min_propensity", "mixed", "rail", "")].state == NO_DATA
    assert got[("ess_ratio", "mixed", "rail", "")].state == NO_DATA


def test_rows_that_name_items_outside_the_catalog_are_ignored():
    acc = Accumulator(POP, COLD)
    acc.impression(
        "p", "rail", [{"item": 10_000, "position": 0, "propensity": 0.5}, {"position": 1}], False, 1.0
    )
    assert acc.slots == 0 and acc.scanned == 1


def test_the_sample_ratio_monitor_reuses_the_experiments_test():
    balanced = m.srm_reading("exp", [1000, 1010], [0.5, 0.5])
    assert (
        balanced.state == OK
        and balanced.value > 0.5
        and balanced.samples == 2010
        and balanced.experiment == "exp"
    )
    skewed = m.srm_reading("exp", [1000, 800], [0.5, 0.5])
    assert skewed.state == ALARM and skewed.value < 0.001
    few = m.srm_reading("exp", [3, 2], [0.5, 0.5])
    assert few.state == NO_DATA and few.value is None and "too few" in few.detail


def test_shadow_canary_and_drift_readings():
    cfg = MonitorConfig(min_shadow_requests=10, max_shadow_error_rate=0.05, max_shadow_drop_rate=0.1)
    shadows = {
        "pdp_similar": {"n": 200, "error_rate": 0.01, "challenger": "rp3beta"},
        "home_new": {"n": 200, "error_rate": 0.30, "challenger": "itemknn"},
        "cart_complete": {"n": 3, "error_rate": 1.0, "challenger": "itemknn"},
    }
    got = by_key(m.shadow_readings(shadows, {"offered": 400, "dropped": 100}, cfg))
    assert got[("shadow_error_rate", "", "pdp_similar", "")].state == OK
    assert got[("shadow_error_rate", "", "home_new", "")].state == ALARM
    assert got[("shadow_error_rate", "", "cart_complete", "")].state == NO_DATA
    drops = got[("shadow_drop_rate", "", "", "")]
    assert drops.state == ALARM and drops.value == 0.25
    assert (
        by_key(m.shadow_readings({}, {"offered": 2, "dropped": 2}, cfg))[
            ("shadow_drop_rate", "", "", "")
        ].state
        == NO_DATA
    )
    assert m.shadow_readings({}, None, cfg) == []  # no worker in this process: no reading

    rollouts = [
        {"surface": "a", "mode": "canary", "challenger": "x", "window": {"requests": 80, "tripped": None}},
        {
            "surface": "b",
            "mode": "canary",
            "challenger": "y",
            "window": {"requests": 60, "tripped": "error rate 40%"},
        },
        {"surface": "c", "mode": "canary", "challenger": "z", "window": None},
        {"surface": "d", "mode": "shadow", "challenger": "z", "window": None},
    ]
    got = by_key(m.canary_readings(rollouts))
    assert set(got) == {("canary_rolled_back", "", s, "") for s in "abc"}
    assert got[("canary_rolled_back", "", "a", "")].state == OK
    back = got[("canary_rolled_back", "", "b", "")]
    assert back.state == ALARM and back.value == 1.0 and "error rate 40%" in back.detail

    assert m.drift_reading(None).state == NO_DATA
    assert m.drift_reading({"data": {"sections": []}}).state == NO_DATA
    quiet = {
        "generated_at": "t",
        "data": {"monitor": {"features": 6, "features_in_alarm": 0, "in_alarm": []}},
    }
    assert m.drift_reading(quiet).state == OK
    loud = {
        "generated_at": "t",
        "data": {"monitor": {"features": 6, "features_in_alarm": 2, "in_alarm": ["a", "b"]}},
    }
    reading = m.drift_reading(loud)
    assert reading.state == ALARM and reading.value == 2.0 and "a, b" in reading.detail


def test_the_thresholds_file_is_validated_and_the_shipped_one_loads():
    cfg = m.parse_config({"monitors": {"window_hours": 6, "traffic": "all", "head_exempt": ["popular"]}})
    assert (cfg.window_hours, cfg.traffic, cfg.head_exempt) == (6, "all", ("popular",))
    assert (
        m.parse_config(None) == MonitorConfig() and m.parse_config({"drift": {"bins": 5}}) == MonitorConfig()
    )
    for bad in (
        {"monitors": {"window": 6}},
        {"monitors": {"traffic": "bots"}},
        {"monitors": {"window_hours": 0}},
    ):
        with pytest.raises(ValueError):
            m.parse_config(bad)
    shipped = m.load_config()
    assert shipped.traffic == "real" and shipped.refresh_seconds > 0
    assert shipped.min_propensity < 5e-5 and shipped.min_ess_ratio < 0.006  # below what exploration implies
    assert set(m.STATE_VALUE) == {OK, ALARM, NO_DATA} and m.summarise([]) == {OK: 0, ALARM: 0, NO_DATA: 0}


def test_the_expected_ess_ratio_quoted_in_the_docs_follows_from_the_sampler():
    """docs/mlops.md and configs/monitors.yaml quote these numbers; they come from the exploration
    formula p(rank) = (1 - eps) * softmax(-rank / T) + eps / K at position 0."""
    from reco.explore.sampler import MIN_EPSILON, ExploreConfig, position_probabilities, rank_logits

    def expected_ratio(cfg: ExploreConfig) -> tuple[float, float]:
        scores = -np.arange(cfg.pool, dtype=np.float64)  # distinct scores: ranks 0 .. pool - 1
        p = position_probabilities(
            rank_logits(scores, cfg.temperature), np.ones(cfg.pool, dtype=bool), cfg.epsilon
        )
        return float(cfg.pool**2 / (1.0 / p).sum()), float(p.min())

    rail, floor = expected_ratio(ExploreConfig())
    assert rail == pytest.approx(0.0237, abs=0.0005) and floor == pytest.approx(0.02 / 60)
    listing, floor = expected_ratio(ExploreConfig(temperature=0.5, epsilon=0.01, pool=200))
    assert listing == pytest.approx(0.0103, abs=0.0005) and floor == pytest.approx(5e-5)
    weakest, _ = expected_ratio(ExploreConfig(epsilon=MIN_EPSILON))
    assert weakest > MonitorConfig().min_ess_ratio  # the default threshold sits below every allowed setting
