"""Experiment definitions, bucketing and the A/B statistics, each checked against a known truth."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as sps

from reco.experiments import analysis, assignment
from reco.experiments import simulate as sim
from reco.experiments import stats as st
from reco.experiments.config import (
    HOLDOUT,
    INTERLEAVED,
    Experiment,
    Variant,
    load_experiments,
    parse_experiments,
)
from reco.serving.policy import load_policies

TWO = (Variant("control", "for_you"), Variant("treatment", "for_you_mmr"))


def exp(eid: str = "exp_a", salt: str = "salt", **kw) -> Experiment:
    return Experiment(**{"id": eid, "name": eid, "surfaces": ("home_for_you",), "variants": TWO, "salt": salt, "status": "running"} | kw)  # fmt: skip


IDS = [f"visitor-{i}" for i in range(40_000)]

# ------------------------------------------------------------------ definitions


def test_the_shipped_experiment_file_is_valid_and_changes_no_default():
    policies = load_policies()
    book = load_experiments(policies=set(policies.policies), strict=True)
    assert book.problems == [] and len(book.experiments) >= 2
    for e in book.experiments.values():
        if e.running:  # a shipped running experiment must be harmless: every arm is the surface default
            assert all(v.policy == policies.default_for(s) for v in e.variants for s in e.surfaces)
    assert book.position_bias.enabled and book.swap_for("home_for_you") is not None
    for fixed in ("pdp_bundle", "cart_bundles", "listing_recommended", "search_rerank"):
        assert book.swap_for(fixed) is None  # the order there is not ours to shuffle


def _doc(**over):
    base = {
        "surfaces": ["home_for_you"], "status": "running", "salt": "s",
        "variants": [{"name": "control", "policy": "a"}, {"name": "treatment", "policy": "b"}],
    }  # fmt: skip
    return {"experiments": {"e1": base | over}}


@pytest.mark.parametrize(
    "bad",
    [
        _doc(variants=[{"name": "control", "policy": "nope"}, {"name": "t", "policy": "b"}]),
        _doc(variants=[{"name": "control", "policy": "a"}]),
        _doc(variants=[{"name": "x", "policy": "a"}, {"name": "x", "policy": "b"}]),
        _doc(variants=[{"name": "holdout", "policy": "a"}, {"name": "t", "policy": "b"}]),
        _doc(variants=[{"name": "c", "policy": "a", "weight": 0}, {"name": "t", "policy": "b"}]),
        _doc(surfaces=["nowhere"]),
        _doc(surfaces=[]),
        _doc(status="live"),
        _doc(salt=""),
        _doc(holdout=1.0),
        _doc(primary_metric="vibes"),
        _doc(guardrails=["vibes"]),
        _doc(interleave=True, surfaces=["listing_recommended"]),
        _doc(interleave=True, surfaces=["pdp_bundle"]),
        _doc(interleave=True, variants=[{"name": n, "policy": "a"} for n in ("x", "y", "z")]),
        {"position_bias": {"enabled": True, "surfaces": ["search_rerank"]}},
        {"position_bias": {"enabled": True, "surfaces": ["cart_bundles"]}},
        {"position_bias": {"enabled": True, "rate": 1.5}},
        {"position_bias": {"enabled": True, "swap_prob": 1.0}},
    ],
)
def test_bad_definitions_are_rejected(bad):
    with pytest.raises(ValueError):
        parse_experiments(bad, policies={"a", "b"}, strict=True)
    # the tolerant parse (the API's) drops the definition, says why, and never raises
    book = parse_experiments(bad, policies={"a", "b"}, strict=False)
    assert book.problems and not book.experiments and not book.position_bias.enabled


def test_one_running_experiment_per_surface_and_drafts_do_not_count():
    doc = _doc()
    doc["experiments"]["e2"] = doc["experiments"]["e1"] | {"salt": "other"}
    with pytest.raises(ValueError, match="already has the running experiment"):
        parse_experiments(doc, policies={"a", "b"})
    doc["experiments"]["e2"]["status"] = "draft"
    book = parse_experiments(doc, policies={"a", "b"})
    assert book.running_on("home_for_you").id == "e1" and book.running_on("pdp_similar") is None
    assert (
        parse_experiments({}).experiments == {} and load_experiments("/no/such/file.yaml").experiments == {}
    )


# ------------------------------------------------------------------ bucketing


def test_assignment_is_deterministic_and_does_not_use_the_process_hash():
    # fixed reference values: if these move, every running experiment is silently re-randomised
    assert assignment.bucket("visitor-1", "exp_a", "salt") == 5139
    assert assignment.bucket("visitor-1", "exp_a", "salt", "enrol") == 5346
    assert assignment.bucket("visitor-2", "exp_a", "salt") == 2183
    e = exp()
    first = assignment.assign_many(e, IDS[:2000])
    assert first == assignment.assign_many(e, IDS[:2000])  # sticky
    assert set(first) == {"control", "treatment"}


def test_assignment_is_uniform_and_follows_the_weights():
    got = np.asarray(assignment.assign_many(exp(), IDS))
    srm = st.srm_check([(got == "control").sum(), (got == "treatment").sum()], [0.5, 0.5])
    assert srm.checked and not srm.mismatch and srm.p_value > 0.01
    weighted = exp(variants=(Variant("a", "x", 1), Variant("b", "y", 3), Variant("c", "z", 4)))
    got = np.asarray(assignment.assign_many(weighted, IDS))
    counts = [(got == n).sum() for n in "abc"]
    assert not st.srm_check(counts, [1, 3, 4]).mismatch
    assert st.srm_check(counts, [1, 1, 1]).mismatch  # and the check sees that it is not an even split
    # every bucket lands somewhere, and the ranges are contiguous in listing order
    by_bucket = [assignment.variant_of_bucket(weighted, b) for b in range(assignment.N_BUCKETS)]
    assert by_bucket == sorted(by_bucket) and [by_bucket.count(n) for n in "abc"] == [1250, 3750, 5000]


def test_experiments_split_the_same_visitors_independently_and_a_new_salt_reshuffles():
    a = np.asarray(assignment.assign_many(exp("exp_a"), IDS)) == "treatment"
    b = np.asarray(assignment.assign_many(exp("exp_b"), IDS)) == "treatment"
    c = np.asarray(assignment.assign_many(exp("exp_a", salt="second-run"), IDS)) == "treatment"
    for other in (b, c):
        table = [[(~a & ~other).sum(), (~a & other).sum()], [(a & ~other).sum(), (a & other).sum()]]
        assert sps.chi2_contingency(table, correction=False)[1] > 0.01
        assert 0.48 < (a == other).mean() < 0.52  # knowing one assignment says nothing about the other


def test_holdout_is_logged_and_widening_it_moves_nobody_between_variants():
    small, big = exp(holdout=0.1), exp(holdout=0.4)
    s = np.asarray(assignment.assign_many(small, IDS))
    b = np.asarray(assignment.assign_many(big, IDS))
    assert abs((s == HOLDOUT).mean() - 0.1) < 0.01 and abs((b == HOLDOUT).mean() - 0.4) < 0.01
    assert set(np.flatnonzero(s == HOLDOUT)) <= set(np.flatnonzero(b == HOLDOUT))
    both = (s != HOLDOUT) & (b != HOLDOUT)
    assert (s[both] == b[both]).all()
    assert small.expected_shares == pytest.approx({"control": 0.45, "treatment": 0.45, HOLDOUT: 0.1})
    inter = exp(interleave=True, holdout=0.2)
    got = set(assignment.assign_many(inter, IDS[:3000]))
    assert got == {INTERLEAVED, HOLDOUT} and inter.expected_shares == {INTERLEAVED: 0.8, HOLDOUT: 0.2}


# ------------------------------------------------------------------ sample-ratio mismatch


def test_srm_fires_on_52_48_at_realistic_traffic_and_not_on_a_fair_split():
    off = st.srm_check([10_400, 9_600], [0.5, 0.5])
    assert off.mismatch and off.p_value < 1e-6 and off.chi2 == pytest.approx(32.0)
    assert off.p_value == pytest.approx(sps.chisquare([10_400, 9_600]).pvalue)
    fair = st.srm_check([10_060, 9_940], [0.5, 0.5])
    assert fair.checked and not fair.mismatch
    # the same imbalance on little traffic is not evidence, and tiny experiments are not tested at all
    assert not st.srm_check([104, 96], [0.5, 0.5]).mismatch
    tiny = st.srm_check([3, 1], [0.5, 0.5])
    assert not tiny.checked and tiny.p_value is None and not tiny.mismatch
    assert not st.srm_check([5], [1.0]).checked
    # unequal configured weights are the reference, not 50/50
    assert (
        not st.srm_check([900, 9_100], [0.1, 0.9]).mismatch
        and st.srm_check([900, 9_100], [0.5, 0.5]).mismatch
    )


def test_srm_false_alarm_and_detection_rates_by_simulation():
    rng = np.random.default_rng(0)
    n, reps = 20_000, 40_000
    fair = rng.binomial(n, 0.5, reps)
    p = st.srm_p_values(np.stack([n - fair, fair], axis=1), [0.5, 0.5])
    assert (p < st.SRM_THRESHOLD).mean() < 0.0015  # nominal 0.0005
    assert abs((p < 0.05).mean() - 0.05) < 0.005  # the p-values are calibrated
    off = rng.binomial(n, 0.52, reps)
    assert (st.srm_p_values(np.stack([n - off, off], axis=1), [0.5, 0.5]) < st.SRM_THRESHOLD).mean() > 0.97


# ------------------------------------------------------------------ fixed-horizon tests


def test_welch_matches_scipy_and_reports_relative_lift():
    rng = np.random.default_rng(1)
    c, t = rng.gamma(2.0, 1.0, 400), rng.gamma(2.0, 1.2, 300)
    eff = st.welch(c, t)
    ref = sps.ttest_ind(t, c, equal_var=False)
    assert eff.p_value == pytest.approx(ref.pvalue) and eff.diff == pytest.approx(t.mean() - c.mean())
    ci = ref.confidence_interval(0.95)
    assert (eff.ci_low, eff.ci_high) == pytest.approx((ci.low, ci.high))
    assert eff.rel == pytest.approx(t.mean() / c.mean() - 1) and eff.rel_ci_low < eff.rel < eff.rel_ci_high
    one = st.welch(np.array([1.0]), np.array([2.0, 3.0]))
    assert math.isnan(one.p_value) and one.diff == pytest.approx(1.5)
    flat = st.welch(np.zeros(10), np.zeros(10))
    assert flat.p_value == 1.0 and flat.diff == 0.0


def test_delta_method_variance_matches_the_truth_and_the_naive_one_does_not():
    rng = np.random.default_rng(2)
    u = sim.simulate_users(rng, reps=3000, n=500)
    ratio, var = st.ratio_moments(u.clicks, u.impressions)
    truth = ratio.var(ddof=1)  # the spread of the click-through rate across 3,000 experiments
    assert var.mean() == pytest.approx(truth, rel=0.08)
    _, naive = st.naive_ratio_moments(u.clicks, u.impressions)
    assert naive.mean() < 0.75 * truth  # impressions of one visitor are not independent coins
    # the closed form of Deng, Knoblich and Lu, equation 6, written out
    y, x = u.clicks[0].astype(float), u.impressions[0].astype(float)
    r = y.mean() / x.mean()
    cov = np.cov(y, x, ddof=1)
    eq6 = (cov[0, 0] - 2 * r * cov[0, 1] + r * r * cov[1, 1]) / (len(y) * x.mean() ** 2)
    assert var[0] == pytest.approx(eq6)
    eff = st.ratio_test(y, x, u.clicks[1], u.impressions[1])
    assert eff.method == "delta method" and eff.control == pytest.approx(r)
    assert math.isnan(st.ratio_test(np.zeros(5), np.zeros(5), y, x).p_value)  # no impressions, no test


def test_cuped_removes_rho_squared_of_the_variance_and_stays_unbiased():
    rng = np.random.default_rng(3)
    reps, n, rho, effect = 4000, 400, 0.7, 0.25
    cov = [[1.0, rho], [rho, 1.0]]
    c = rng.multivariate_normal([0.0, 0.0], cov, (reps, n))
    t = rng.multivariate_normal([effect, 0.0], cov, (reps, n))
    adj_c, adj_t, theta = st.cuped_adjust(c[..., 0], c[..., 1], t[..., 0], t[..., 1])
    raw = t[..., 0].mean(axis=1) - c[..., 0].mean(axis=1)
    adj = adj_t.mean(axis=1) - adj_c.mean(axis=1)
    assert adj.var() / raw.var() == pytest.approx(1 - rho**2, rel=0.08)  # 0.51
    assert adj.mean() == pytest.approx(effect, abs=0.005) and raw.mean() == pytest.approx(effect, abs=0.005)
    assert theta.mean() == pytest.approx(rho, abs=0.01)  # cov(Y, X) / var(X) with unit variances
    # the reported standard error shrinks by the same factor, and the test keeps its level under A/A
    one = st.cuped(c[0, :, 0], c[0, :, 1], t[0, :, 0], t[0, :, 1])
    plain = st.welch(c[0, :, 0], t[0, :, 0])
    assert one.variance_ratio == pytest.approx(1 - one.rho**2) and one.rho == pytest.approx(rho, abs=0.06)
    assert one.effect.se / plain.se == pytest.approx(math.sqrt(1 - rho**2), rel=0.08)
    c2 = rng.multivariate_normal([0.0, 0.0], cov, (reps, n))
    a1, a2, _ = st.cuped_adjust(c[..., 0], c[..., 1], c2[..., 0], c2[..., 1])
    p = st.z_from_moments(*st.moments(a1), *st.moments(a2))[2]
    assert abs((p < 0.05).mean() - 0.05) < 0.012
    # a useless covariate changes nothing; a constant one is ignored
    noise = rng.standard_normal(n)
    assert st.cuped(c[0, :, 0], noise, t[0, :, 0], noise[::-1]).variance_ratio > 0.97
    assert st.cuped(c[0, :, 0], np.ones(n), t[0, :, 0], np.ones(n)).theta == 0.0


# ------------------------------------------------------------------ sequential testing


def test_msprt_statistic_is_the_papers_formula_and_the_interval_inverts_it():
    n, sigma2, tau2, diff = 500, 2.3, 0.04, 0.21
    # Johari et al. (KDD 2017), equation 11: two streams, n pairs, common variance sigma^2
    eq11 = math.sqrt(2 * sigma2 / (2 * sigma2 + n * tau2)) * math.exp(
        n**2 * tau2 * diff**2 / (4 * sigma2 * (2 * sigma2 + n * tau2))
    )
    assert math.exp(float(st.msprt_log_lambda(diff, 2 * sigma2 / n, tau2))) == pytest.approx(eq11)
    # one stream, same paper: sigma / sqrt(sigma^2 + n tau^2) * exp(n^2 tau^2 d^2 / (2 sigma^2 (sigma^2 + n tau^2)))
    one = math.sqrt(sigma2 / (sigma2 + n * tau2)) * math.exp(
        n**2 * tau2 * diff**2 / (2 * sigma2 * (sigma2 + n * tau2))
    )
    assert math.exp(float(st.msprt_log_lambda(diff, sigma2 / n, tau2))) == pytest.approx(one)
    # the interval is exactly the set of null values the test does not reject
    var = 2 * sigma2 / n
    hw = float(st.msprt_half_width(var, tau2, 0.05))
    assert float(st.msprt_log_lambda(diff, var, tau2, theta0=diff + hw)) == pytest.approx(math.log(20))
    assert float(st.msprt_log_lambda(diff, var, tau2, theta0=diff - hw * 0.99)) < math.log(20)
    look = st.sequential_look(diff, var, tau2)
    assert (look.ci_low, look.ci_high) == pytest.approx((diff - hw, diff + hw)) and 0 < look.p_value <= 1
    # no variance, no evidence (the paper sets Lambda to 1)
    assert float(st.msprt_log_lambda(0.3, 0.0, tau2)) == 0.0 and math.isinf(
        float(st.msprt_half_width(0.0, tau2))
    )
    r = st.mixture_scale(0.05)
    assert r == pytest.approx(2 * math.log(20) + math.log1p(r)) and 8.0 < r < 8.5
    # that scale is where the interval at the planned look is narrowest
    widths = [float(st.msprt_half_width(1.0, k)) for k in (r / 2, r, r * 2)]
    assert widths[1] < widths[0] and widths[1] < widths[2]


def test_always_valid_inference_holds_its_level_under_continuous_peeking():
    """Look after every single observation. The naive test is wrong about a third of the time; the
    mixture SPRT stays at or below alpha, and its interval holds the truth at every look at once."""
    rng = np.random.default_rng(4)
    reps, n_max, alpha, sigma = 2000, 2000, 0.05, 1.0
    n = np.arange(1, n_max + 1)
    var = 2 * sigma**2 / n  # known variance: the case the theorem is exact for
    tau2 = st.tau2_for(2 * sigma**2 / (n_max / 2), alpha)
    tol = 3 * math.sqrt(alpha * (1 - alpha) / reps)  # three Monte-Carlo standard errors

    def stream(effect: float):
        c = np.cumsum(rng.standard_normal((reps, n_max)), axis=1) / n
        t = np.cumsum(rng.standard_normal((reps, n_max)) + effect, axis=1) / n
        return t - c

    diff = stream(0.0)
    naive = 2 * sps.norm.sf(np.abs(diff) / np.sqrt(var))
    assert (naive.min(axis=1) < alpha).mean() > 0.30
    assert (naive[:, -1] < alpha).mean() == pytest.approx(alpha, abs=tol)  # one look is fine
    av = st.always_valid_p(st.msprt_log_lambda(diff, var, tau2))
    assert (np.diff(av, axis=1) <= 0).all() and av.max() <= 1.0  # a running minimum
    assert (av[:, -1] <= alpha).mean() <= alpha + tol
    lo, hi = st.always_valid_interval(diff, var, tau2, alpha)
    assert ((lo <= 0) & (hi >= 0)).all(axis=1).mean() >= 1 - alpha - tol
    # the same guarantee for a p-value threshold other than alpha
    assert (av[:, -1] <= 0.2).mean() <= 0.2 + 3 * math.sqrt(0.2 * 0.8 / reps)

    effect = 0.2
    diff = stream(effect)
    av = st.always_valid_p(st.msprt_log_lambda(diff, var, tau2))
    lo, hi = st.always_valid_interval(diff, var, tau2, alpha)
    assert (av[:, -1] <= alpha).mean() > 0.95  # and it finds a real effect
    assert ((lo <= effect) & (effect <= hi)).all(axis=1).mean() >= 1 - alpha - tol
    assert (hi - lo)[:, -1].mean() < (hi - lo)[:, 99].mean()  # the interval narrows as data arrives


def test_msprt_on_conversions_with_unequal_arms_and_plug_in_variance():
    """Binary data, a 70/30 split, visitors arriving in random order, variance estimated as it goes:
    none of the paper's simplifications. The general variance form must still hold alpha."""
    rng = np.random.default_rng(5)
    reps, n_max, alpha, p0 = 2000, 4000, 0.05, 0.10
    treated = rng.random((reps, n_max)) < 0.3
    y = rng.random((reps, n_max)) < p0
    n_t = np.cumsum(treated, axis=1)
    n_c = np.arange(1, n_max + 1) - n_t
    with np.errstate(divide="ignore", invalid="ignore"):
        p_t = np.cumsum(y & treated, axis=1) / n_t
        p_c = np.cumsum(y & ~treated, axis=1) / n_c
        var = p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c
    tau2 = st.tau2_for(p0 * (1 - p0) * (1 / (0.3 * n_max / 2) + 1 / (0.7 * n_max / 2)), alpha)
    av = st.always_valid_p(st.msprt_log_lambda(p_t - p_c, var, tau2))
    tol = 3 * math.sqrt(alpha * (1 - alpha) / reps)
    assert (av[:, -1] <= alpha).mean() <= alpha + tol
    naive = st.z_from_moments(p_c, p_c * (1 - p_c) / n_c, p_t, p_t * (1 - p_t) / n_t)[2]
    assert (naive[:, 200:].min(axis=1) < alpha).mean() > 0.30


def test_small_helpers():
    for a, b in [(0, 0), (3, 3), (9, 1), (40, 60), (0, 7), (120, 81)]:
        expected = 1.0 if a + b == 0 else sps.binomtest(a, a + b, 0.5).pvalue
        assert float(st.sign_test_p(a, b)) == pytest.approx(expected)
    lo, hi = st.wilson_interval(50, 1000)
    assert lo < 0.05 < hi and float(st.wilson_interval(0, 0)[0]) == 0.0
    # PLAN.md 9.3: "from 3.0% to 3.6% needs about 13,000 users per arm by the usual rule of thumb"
    assert round(16 * 0.03 * 0.97 / 0.006**2) == 12_933
    assert st.sample_size_two_proportions(0.03, 0.036) == 13_911
    assert st.sample_size_mean(1.0, 0.1) == 1570 and st.sample_size_mean(1.0, 0.0) == 0


# ------------------------------------------------------------------ analysis of an experiment


def _units(rng, n, lift=0.0, weights=(0.5, 0.5), names=("control", "treatment")):
    variant = rng.choice(names, n, p=weights)
    rows = []
    for v in variant:
        u = sim.simulate_users(rng, 1, 1, lift=lift if v == names[-1] else 0.0)
        rows.append({
            "variant": v, "impressions": int(u.impressions[0, 0]), "clicks": int(u.clicks[0, 0]),
            "pre_clicks": int(u.pre_clicks[0, 0]), "latency_ms": 20.0 * int(u.impressions[0, 0]), "fallbacks": 0,
        })  # fmt: skip
    return analysis.Units.from_rows(rows)


def test_analysis_finds_a_planted_lift_and_reports_both_kinds_of_interval():
    rng = np.random.default_rng(6)
    e = exp(guardrails=("latency_ms", "fallback_rate"), planned_units=6000)
    out = analysis.analyze(e, _units(rng, 6000, lift=0.6))
    assert out["units"] == 6000 and not out["srm"]["mismatch"] and out["illustrative"] is True
    assert "far too little traffic" in out["caveat"]
    assert [r["variant"] for r in out["exposures"]] == ["control", "treatment"]
    (comp,) = out["comparisons"]
    by = {m["metric"]: m for m in comp["metrics"]}
    assert comp["metrics"][0]["metric"] == "ctr" and comp["metrics"][0]["role"] == "primary"
    assert {m["metric"] for m in comp["metrics"] if m["role"] == "guardrail"} == {
        "latency_ms",
        "fallback_rate",
    }
    ctr = by["ctr"]
    assert ctr["method"] == "delta method" and ctr["p_value"] < 0.001 and ctr["av_p_value"] < 0.05
    assert ctr["rel"] == pytest.approx(0.6, abs=0.2) and ctr["ci_low"] > 0
    # the always-valid interval is wider than the fixed-horizon one, and both hold the true difference
    assert ctr["av_ci_low"] < ctr["ci_low"] < ctr["diff"] < ctr["ci_high"] < ctr["av_ci_high"]
    assert ctr["av_ci_low"] < 0.05 * 0.6 < ctr["av_ci_high"]
    assert by["latency_ms"]["diff"] == pytest.approx(0.0, abs=1e-9) and by["latency_ms"]["lower_is_better"]
    assert (
        by["clicks_per_user"]["method"] == "welch" and by["clickers"]["treatment"] > by["clickers"]["control"]
    )
    assert comp["cuped"]["variance_ratio"] < 1.0 and comp["cuped"]["diff"] > 0
    assert ctr["needed_per_arm"] > 1000  # what a 10% lift would take


def test_analysis_of_an_aa_test_a_broken_split_and_almost_no_data():
    rng = np.random.default_rng(7)
    e = exp(holdout=0.2)
    aa = analysis.analyze(
        e, _units(rng, 3000, weights=(0.4, 0.4, 0.2), names=("control", "treatment", HOLDOUT))
    )
    assert [r["variant"] for r in aa["exposures"]] == ["control", "treatment", HOLDOUT]
    assert not aa["srm"]["mismatch"] and aa["warnings"] == []
    assert aa["comparisons"][0]["metrics"][0]["av_p_value"] > 0.05
    assert (
        aa["comparisons"][0]["n_control"] + aa["comparisons"][0]["n_treatment"] < 3000
    )  # holdout is not compared
    broken = analysis.analyze(exp(), _units(rng, 3000, weights=(0.6, 0.4)))
    assert broken["srm"]["mismatch"] and "Sample-ratio mismatch" in broken["warnings"][0]
    # three visitors: nothing can be tested, and nothing may come out as NaN (the API returns JSON)
    few = analysis.analyze(
        exp(), analysis.Units.from_rows([{"variant": v} for v in ("control", "treatment", "control")])
    )
    assert few["srm"]["checked"] is False
    row = few["comparisons"][0]["metrics"][0]
    assert row["p_value"] is None and row["av_p_value"] is None and few["comparisons"][0]["cuped"] is None
    empty = analysis.analyze(exp(), analysis.Units.from_rows([]))
    assert empty["units"] == 0 and empty["exposures"][0]["observed_share"] is None
    sim_out = analysis.analyze(exp(), _units(rng, 50), simulated=True)
    assert sim_out["illustrative"] is False and sim_out["caveat"] == "Simulated visitors."


def test_analysis_compares_every_variant_with_the_control():
    rng = np.random.default_rng(8)
    three = (Variant("control", "a"), Variant("b", "b"), Variant("c", "c", 2.0))
    out = analysis.analyze(
        exp(variants=three), _units(rng, 2000, weights=(0.25, 0.25, 0.5), names=("control", "b", "c"))
    )
    assert [c["treatment"] for c in out["comparisons"]] == ["b", "c"] and not out["srm"]["mismatch"]
    assert all(c["control"] == "control" for c in out["comparisons"])
