"""Off-policy estimators checked against known truth, and the propensities they rest on.

How the statistical tests are built. An estimator is run on R independent logs. For "unbiased" the
mean error over the logs must be within Z_OK standard errors of zero; for "biased" it must be beyond
Z_BAD. Under a normal law a true zero is beyond 4 standard errors about 6 times in 100,000, and the
seeds are fixed, so a test that passes once passes always; the thresholds are far from the measured
values on both sides (unbiased cases measured below 2, biased cases above 6).

Everything that involves the simulator is SIMULATED DATA.
"""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.stats import rankdata

from reco.explore.sampler import (
    ExploreConfig,
    position_probabilities,
    rank_logits,
    sample_slate,
    slate_log_prob,
)
from reco.ope import estimators as est
from reco.ope import propensity as pp
from reco.ope.reward_model import crossfit_cascade_q, crossfit_q, fit_logistic, fit_ridge, fold_ids
from reco.ope.simbench import SINGLE_ESTIMATORS, SLATE_ESTIMATORS, single_estimates, slate_estimates
from reco.sim.logs import collect_log, policy_value
from reco.sim.policies import SlatePolicy, category_scorer, popularity_scorer
from reco.sim.variants import make_env
from reco.sim.world import World

Z_OK, Z_BAD = 4.0, 4.0

configs = st.builds(
    ExploreConfig,
    temperature=st.floats(0.05, 20.0, allow_nan=False),
    epsilon=st.floats(0.005, 1.0, allow_nan=False),
)


def _scores(seed: int, b: int, n: int, ties: bool) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if not ties:
        return rng.normal(size=(b, n))
    s = rng.integers(0, 3, size=(b, n)).astype(np.float64)
    s[rng.random((b, n)) < 0.15] = -np.inf
    s[rng.random((b, n)) < 0.05] = np.nan
    return s


# --------------------------------------------------------------------------------------
# propensities: the array code must be the sampler's distribution, exactly
# --------------------------------------------------------------------------------------


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 2**31), st.integers(2, 9), st.integers(1, 4), configs, st.booleans())
def test_batch_propensities_equal_the_sampler(seed, n, k, cfg, ties):
    k = min(k, n)
    scores = _scores(seed, 6, n, ties)
    order, prop = pp.batch_sample_slates(scores, k, cfg, np.random.default_rng(seed + 1))
    assert all(len(set(row)) == k for row in order.tolist())
    again, dist = pp.batch_slate_propensities(scores, order, cfg, full=True)
    assert np.allclose(again, prop, rtol=0, atol=1e-12)
    for i in range(len(scores)):
        assert np.allclose(pp.reference_slate_propensities(scores[i], order[i], cfg), prop[i], atol=1e-12)
        assert abs(slate_log_prob(scores[i], order[i], cfg) - np.log(prop[i]).sum()) < 1e-9
        # the first conditional distribution is the sampler's own function, value for value
        alive = np.ones(n, dtype=bool)
        expected = position_probabilities(rank_logits(scores[i], cfg.temperature), alive, cfg.epsilon)
        assert np.allclose(dist[i, 0], expected, atol=1e-12)
    assert pp.audit_against_sampler(scores, order, prop, cfg) < 1e-9


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 2**31), st.integers(2, 9), st.integers(1, 4), configs, st.booleans())
def test_propensities_sum_to_one(seed, n, k, cfg, ties):
    k = min(k, n)
    scores = _scores(seed, 5, n, ties)
    order, _ = pp.batch_sample_slates(scores, k, cfg, np.random.default_rng(seed))
    prop, dist = pp.batch_slate_propensities(scores, order, cfg, full=True)
    assert np.allclose(dist.sum(axis=2), 1.0, atol=1e-12)  # every position, given the logged prefix
    assert (dist >= 0).all() and ((prop > 0) & (prop <= 1 + 1e-12)).all()
    for j in range(1, k):  # an item already placed has probability zero afterwards
        used = np.take_along_axis(dist[:, j, :], order[:, :j], axis=1)
        assert (used == 0).all()
    assert np.allclose(pp.first_position_distribution(scores, cfg).sum(axis=1), 1.0, atol=1e-12)


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 2**31), st.integers(2, 5), st.integers(1, 3), configs)
def test_slate_probabilities_sum_to_one_over_all_slates(seed, n, k, cfg):
    k = min(k, n)
    scores = _scores(seed, 1, n, ties=seed % 2 == 0)
    slates = np.array(list(itertools.permutations(range(n), k)))
    prop = pp.batch_slate_propensities(np.repeat(scores, len(slates), axis=0), slates, cfg)
    assert abs(prop.prod(axis=1).sum() - 1.0) < 1e-10


def test_sampled_slates_follow_the_stated_propensities():
    cfg = ExploreConfig(temperature=1.5, epsilon=0.2)
    scores = np.array([2.0, 1.0, 1.0, -0.5])  # with a tie
    slates = np.array(list(itertools.permutations(range(4), 2)))
    p = pp.batch_slate_propensities(np.tile(scores, (len(slates), 1)), slates, cfg).prod(axis=1)
    index = {tuple(s): i for i, s in enumerate(slates.tolist())}

    n = 200_000
    order, _ = pp.batch_sample_slates(np.tile(scores, (n, 1)), 2, cfg, np.random.default_rng(0))
    freq = np.bincount([index[tuple(s)] for s in order.tolist()], minlength=len(slates)) / n
    assert (np.abs(freq - p) < 4.5 * np.sqrt(p * (1 - p) / n)).all()

    # and the sampler itself draws from the same distribution
    m = 20_000
    rng = np.random.default_rng(1)
    counts = np.zeros(len(slates))
    for _ in range(m):
        counts[index[tuple(sample_slate(scores, 2, cfg, rng).order.tolist())]] += 1
    assert (np.abs(counts / m - p) < 4.5 * np.sqrt(p * (1 - p) / m)).all()


def test_dense_ranks_and_tie_removal():
    s = _scores(3, 20, 7, ties=True)
    finite = np.where(np.isfinite(s), s, -np.inf)
    expected = np.stack([rankdata(-row, method="dense") - 1 for row in finite])
    assert np.array_equal(pp.dense_ranks(s), expected)
    assert pp.has_ties(s)
    o = pp.ordinal_scores(s)
    assert not pp.has_ties(o)
    assert (np.sort(-o, axis=1) == np.arange(7)).all()
    # order is preserved wherever the scores differed
    i, j = 0, 1
    better = finite[:, i] > finite[:, j]
    assert (o[better, i] > o[better, j]).all()
    # tie-free scores keep their distribution when made ordinal
    t = _scores(4, 20, 7, ties=False)
    cfg = ExploreConfig(temperature=1.3, epsilon=0.1)
    assert np.allclose(
        pp.first_position_distribution(t, cfg), pp.first_position_distribution(pp.ordinal_scores(t), cfg)
    )


def test_pool_rule_gives_zero_probability_outside_the_pool():
    cfg = ExploreConfig(temperature=2.0, epsilon=0.3)
    scores = pp.ordinal_scores(_scores(5, 300, 10, ties=False))
    eligible = pp.top_pool(scores, 4)
    assert pp.top_pool(scores, 10) is None and eligible.sum(axis=1).tolist() == [4] * 300
    assert (np.where(eligible, scores, -np.inf).max(axis=1) == 0).all()  # the best candidate is always in
    first = pp.first_position_distribution(scores, cfg, eligible)
    assert np.allclose(first.sum(axis=1), 1.0) and (first[~eligible] == 0).all()
    order, prop = pp.batch_sample_slates(scores, 3, cfg, np.random.default_rng(0), eligible)
    assert np.take_along_axis(eligible, order, axis=1).all()
    assert pp.audit_against_sampler(scores, order, prop, cfg, eligible=eligible) < 1e-9
    # slates of a policy with full support, judged by the policy with the pool
    wide, _ = pp.batch_sample_slates(scores, 3, cfg, np.random.default_rng(1))
    judged = pp.batch_slate_propensities(scores, wide, cfg, eligible=eligible)
    inside = np.take_along_axis(eligible, wide, axis=1)
    assert (judged[~inside] == 0).all()
    first_out = (~inside).argmax(axis=1)
    has_out = (~inside).any(axis=1)
    for i in np.flatnonzero(has_out)[:50]:
        assert (judged[i, first_out[i] :] == 0).all()  # nothing after an impossible prefix
    assert (judged[~has_out] > 0).all()
    with pytest.raises(ValueError):
        pp.batch_slate_propensities(scores, wide, cfg, eligible=pp.top_pool(scores, 2))


def test_audit_rejects_wrong_propensities():
    cfg = ExploreConfig(temperature=1.0, epsilon=0.1)
    scores = _scores(1, 50, 6, ties=False)
    order, prop = pp.batch_sample_slates(scores, 3, cfg, np.random.default_rng(0))
    with pytest.raises(AssertionError):
        pp.audit_against_sampler(scores, order, prop * 1.01, cfg)
    with pytest.raises(AssertionError):
        pp.audit_against_sampler(scores, order, prop, ExploreConfig(temperature=1.1, epsilon=0.1))


def test_exact_position_marginals_match_enumeration():
    cfg = ExploreConfig(temperature=1.7, epsilon=0.15)
    n, k = 5, 3
    scores = -np.arange(n, dtype=np.float64)  # candidate r has rank r
    brute = np.zeros((n, k))
    for slate in itertools.permutations(range(n), k):
        p = pp.reference_slate_propensities(scores, np.array(slate), cfg).prod()
        for j, item in enumerate(slate):
            brute[item, j] += p
    exact = pp.rank_position_marginals(n, k, cfg, method="exact")
    assert np.allclose(exact, brute, atol=1e-12)
    assert np.allclose(exact.sum(axis=0), 1.0) and (exact.sum(axis=1) <= 1 + 1e-12).all()
    assert exact[0, 0] > exact[1, 0] > exact[4, 0]  # better ranks are shown first more often
    mc = pp.rank_position_marginals(n, k, cfg, method="mc", n_samples=200_000, seed=0)
    assert np.abs(mc - exact).max() < 0.006
    assert pp.marginal_method(20, 5, cfg) == "exact" and pp.marginal_method(60, 12, cfg) == "monte carlo"


def test_logged_item_marginals():
    cfg = ExploreConfig(temperature=1.7, epsilon=0.15)
    scores = pp.ordinal_scores(_scores(2, 40, 6, ties=False))
    order, _ = pp.batch_sample_slates(scores, 3, cfg, np.random.default_rng(0))
    m = pp.logged_item_marginals(scores, order, cfg)
    table = pp.rank_position_marginals(6, 3, cfg)
    assert m.shape == (40, 3, 3)
    ranks = np.take_along_axis(pp.dense_ranks(scores), order, axis=1)
    assert np.allclose(m, table[ranks])
    with pytest.raises(ValueError):
        pp.logged_item_marginals(_scores(2, 40, 6, ties=True), order, cfg)
    eligible = pp.top_pool(scores, 4)
    restricted = pp.logged_item_marginals(scores, order, cfg, eligible)
    inside = np.take_along_axis(eligible, order, axis=1)
    assert (restricted[~inside] == 0).all() and (restricted[inside].sum(axis=-1) > 0).all()


# --------------------------------------------------------------------------------------
# one action per row: a problem built in NumPy, where every expectation is known
# --------------------------------------------------------------------------------------

N_ACT = 6
_W = np.random.default_rng(100).normal(size=(3, N_ACT))
_L = np.random.default_rng(101).normal(size=(3, N_ACT)) * 0.4
_T = np.random.default_rng(102).normal(size=(3, N_ACT)) * 0.9
EMB = np.arange(N_ACT) // 2  # three groups of two actions


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _problem(seed: int, n: int, through_embedding: bool = False, uniform_logging: bool = False):
    """Contexts, both policies, the true mean reward of every action and one logged action per row."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    q = 1.0 / (1.0 + np.exp(-(x @ _W - 0.5)))
    q[:, 1::2] *= 0.4  # within a group the second action is much worse
    if through_embedding:
        q = q[:, EMB * 2]  # the reward depends on the action only through its group
    pi_log = np.full((n, N_ACT), 1.0 / N_ACT) if uniform_logging else _softmax(x @ _L)
    pi_tgt = _softmax(x @ _T + np.where(np.arange(N_ACT) % 2 == 0, 1.0, -1.0))  # prefers the better action
    u = rng.random(n)
    a = np.minimum((np.cumsum(pi_log, axis=1) < u[:, None]).sum(axis=1), N_ACT - 1)
    r = (rng.random(n) < q[np.arange(n), a]).astype(np.float64)
    return {
        "x": x,
        "q": q,
        "pi_log": pi_log,
        "pi_tgt": pi_tgt,
        "a": a,
        "r": r,
        "truth": (pi_tgt * q).sum(axis=1),
    }


def _z(errors: list[float]) -> float:
    e = np.asarray(errors)
    return float(e.mean() / (e.std(ddof=1) / np.sqrt(len(e))))


def _errors(fn, reps: int = 200, n: int = 1000, **kw) -> list[float]:
    """Estimate minus the mean true value of the same contexts: zero in expectation iff unbiased."""
    out = []
    for rep in range(reps):
        p = _problem(1000 + rep, n, **kw)
        rows = np.arange(n)
        p["p_t"], p["p_l"] = p["pi_tgt"][rows, p["a"]], p["pi_log"][rows, p["a"]]
        p["q_logged"], p["q_target"] = p["q"][rows, p["a"]], p["truth"]
        out.append(fn(p).value - float(p["truth"].mean()))
    return out


def test_ips_and_snips_are_unbiased_and_the_logged_mean_is_not():
    assert abs(_z(_errors(lambda p: est.ips(p["r"], p["p_t"], p["p_l"])))) < Z_OK
    snips = _errors(lambda p: est.snips(p["r"], p["p_t"], p["p_l"]))
    assert abs(np.mean(snips)) < 0.005  # consistent, with a bias of order 1/n
    assert abs(_z(_errors(lambda p: est.logged_mean(p["r"])))) > Z_BAD


def test_clipping_biases_ips_downward():
    """Rewards are non-negative, so cutting weights can only lower the estimate (Strehl et al. 2010)."""
    pairs = []
    for rep in range(100):
        p = _problem(rep, 1000)
        rows = np.arange(1000)
        args = (p["r"], p["pi_tgt"][rows, p["a"]], p["pi_log"][rows, p["a"]])
        clipped, plain = est.clipped_ips(*args, 2.0), est.ips(*args)
        assert clipped.value <= plain.value + 1e-12
        assert 0 < clipped.diagnostics["share_clipped"] < 1 and clipped.diagnostics["max_weight"] == 2.0
        assert clipped.diagnostics["max_weight_unclipped"] == plain.diagnostics["max_weight"]
        assert est.clipped_ips(*args, 1e9).value == pytest.approx(plain.value)
        pairs.append(clipped.value - float(p["truth"].mean()))
    assert _z(pairs) < -Z_BAD


def test_direct_method_is_as_good_as_its_reward_model():
    p = _problem(0, 2000)
    assert est.direct_method(p["truth"]).value == pytest.approx(p["truth"].mean())  # the true model
    wrong = (p["pi_tgt"] * 0.3).sum(axis=1)
    assert est.direct_method(wrong).value == pytest.approx(0.3)  # a constant model returns its constant


def test_doubly_robust_needs_only_one_of_its_two_inputs():
    """Dudik et al. (2011): unbiased if the propensities are right or the reward model is right."""
    q_wrong = 0.3
    uniform = 1.0 / N_ACT

    def right_propensity_wrong_model(p):
        return est.doubly_robust(
            p["r"], p["p_t"], p["p_l"], np.full_like(p["r"], q_wrong), np.full_like(p["r"], q_wrong)
        )

    def wrong_propensity_right_model(p):
        return est.doubly_robust(
            p["r"], p["p_t"], np.full_like(p["p_l"], uniform), p["q_logged"], p["q_target"]
        )

    def both_wrong(p):
        return est.doubly_robust(
            p["r"],
            p["p_t"],
            np.full_like(p["p_l"], uniform),
            np.full_like(p["r"], q_wrong),
            np.full_like(p["r"], q_wrong),
        )

    def ips_wrong_propensity(p):
        return est.ips(p["r"], p["p_t"], np.full_like(p["p_l"], uniform))

    assert abs(_z(_errors(right_propensity_wrong_model))) < Z_OK
    assert abs(_z(_errors(wrong_propensity_right_model))) < Z_OK
    assert abs(_z(_errors(both_wrong))) > Z_BAD
    assert abs(_z(_errors(ips_wrong_propensity))) > Z_BAD
    # with a good model the correction term is small, so DR is less variable than IPS
    dr = _errors(lambda p: est.doubly_robust(p["r"], p["p_t"], p["p_l"], p["q_logged"], p["q_target"]))
    ips = _errors(lambda p: est.ips(p["r"], p["p_t"], p["p_l"]))
    assert abs(_z(dr)) < Z_OK and np.std(dr) < 0.8 * np.std(ips)


def test_switch_dr_interpolates_between_the_direct_method_and_dr():
    """Wang et al. (2017): weights above tau fall back to the model. tau = 0 is DM, tau = inf is DR."""
    p = _problem(5, 3000)
    rows = np.arange(3000)
    q_hat = np.clip(p["q"] + 0.15, 0, 1)  # a biased model
    q_target = (p["pi_tgt"] * q_hat).sum(axis=1)
    args = (p["r"], p["a"], p["pi_tgt"], p["pi_log"], q_hat)
    dm = est.direct_method(q_target)
    dr = est.doubly_robust(
        p["r"], p["pi_tgt"][rows, p["a"]], p["pi_log"][rows, p["a"]], q_hat[rows, p["a"]], q_target
    )
    assert est.switch_dr(*args, tau=0.0).value == pytest.approx(dm.value)
    assert est.switch_dr(*args, tau=1e12).value == pytest.approx(dr.value)
    mid = est.switch_dr(*args, tau=2.0)
    assert 0 < mid.diagnostics["share_clipped"] < 1 and mid.diagnostics["max_weight"] <= 2.0
    assert min(dm.value, dr.value) - 0.05 < mid.value < max(dm.value, dr.value) + 0.05


def test_mips_is_unbiased_only_when_the_embedding_carries_the_whole_effect():
    """Saito and Joachims (2022), Assumption 3.2 (no direct effect of the action given its embedding)."""

    def mips(p):
        return est.mips(p["r"], p["a"], p["pi_tgt"], p["pi_log"], EMB)

    assert abs(_z(_errors(mips, through_embedding=True))) < Z_OK
    # here the target prefers the better action inside each group, which the embedding cannot see
    assert _z(_errors(mips)) < -Z_BAD
    p = _problem(3, 5000)
    rows = np.arange(5000)
    plain = est.ips(p["r"], p["pi_tgt"][rows, p["a"]], p["pi_log"][rows, p["a"]])
    assert mips(p).ess > plain.ess and mips(p).diagnostics["max_weight"] < plain.diagnostics["max_weight"]
    per_row = est.mips(p["r"], p["a"], p["pi_tgt"], p["pi_log"], np.tile(EMB, (5000, 1)))
    assert per_row.value == pytest.approx(mips(p).value)


def test_replay_on_uniform_logs():
    """Li et al. (2011): keep the events where the evaluated policy agrees with a uniform logger."""
    errors = []
    for rep in range(200):
        p = _problem(rep, 3000, uniform_logging=True)
        rows = np.arange(3000)
        choice = p["pi_tgt"].argmax(axis=1)  # a deterministic policy
        match = p["a"] == choice
        e = est.replay(p["r"], match)
        assert e.value == pytest.approx(p["r"][match].mean()) and e.ess == pytest.approx(match.sum())
        as_snips = est.snips(p["r"], match.astype(float), np.full(3000, 1.0 / N_ACT))
        assert e.value == pytest.approx(as_snips.value)
        errors.append(e.value - float(p["q"][rows, choice].mean()))
    assert abs(_z(errors)) < Z_OK
    assert 0.1 < match.mean() < 0.25  # about one event in six is used


def test_normal_intervals_cover_and_bootstrap_agrees():
    big = _problem(999, 1_000_000)
    truth = float(big["truth"].mean())  # standard error about 0.0002
    covered, widths = [], []
    for rep in range(300):
        p = _problem(5000 + rep, 1000)
        rows = np.arange(1000)
        e = est.ips(p["r"], p["pi_tgt"][rows, p["a"]], p["pi_log"][rows, p["a"]])
        covered.append(e.covers(truth))
        widths.append(e.ci_high - e.ci_low)
    # 300 trials at a true 95%: the count is binomial with standard error 1.3 points
    assert 0.90 <= np.mean(covered) <= 0.99
    boot = est.ips(
        p["r"], p["pi_tgt"][rows, p["a"]], p["pi_log"][rows, p["a"]], ci="bootstrap", n_boot=400, seed=1
    )
    same = est.ips(
        p["r"], p["pi_tgt"][rows, p["a"]], p["pi_log"][rows, p["a"]], ci="bootstrap", n_boot=400, seed=1
    )
    assert boot.ci_method.startswith("percentile bootstrap") and e.ci_method == "normal approximation"
    assert (boot.ci_low, boot.ci_high) == (same.ci_low, same.ci_high)
    assert boot.value == e.value and boot.ci_low < boot.value < boot.ci_high
    assert 0.75 < (boot.ci_high - boot.ci_low) / (e.ci_high - e.ci_low) < 1.25
    narrow = est.ips(p["r"], p["pi_tgt"][rows, p["a"]], p["pi_log"][rows, p["a"]], alpha=0.5)
    assert narrow.ci_high - narrow.ci_low < e.ci_high - e.ci_low


def test_diagnostics_and_support_check():
    assert est.effective_sample_size(np.ones(50)) == pytest.approx(50)
    assert est.effective_sample_size(np.array([0, 0, 3.0, 0])) == pytest.approx(1)
    assert est.effective_sample_size(np.zeros(4)) == 0.0
    d = est.weight_diagnostics(np.array([1.0, 2.0, 2.0]), raw=np.array([1.0, 2.0, 7.0]))
    assert d["share_clipped"] == pytest.approx(1 / 3) and d["max_weight_unclipped"] == 7.0
    assert d["max_weight"] == 2.0 and d["mean_weight"] == pytest.approx(5 / 3)
    s = est.support_diagnostics(np.array([[0.5, 0.5], [1.0, 0.0]]), np.array([[1.0, 0.0], [0.3, 0.7]]))
    assert s["unsupported_mass"] == pytest.approx(0.25) and s["min_log_propensity"] == pytest.approx(0.3)
    with pytest.raises(ValueError, match="no support"):
        est.ips(np.ones(2), np.array([0.5, 0.5]), np.array([0.5, 0.0]))
    # a logged action the target never takes simply carries no weight
    assert est.ips(np.ones(2), np.array([0.5, 0.0]), np.array([0.5, 0.0])).value == pytest.approx(0.5)
    e = est.ips(np.array([1.0, 0.0, 1.0]), np.full(3, 0.5), np.full(3, 0.25))
    assert set(e.to_json()) == {
        "name",
        "value",
        "se",
        "ci_low",
        "ci_high",
        "ci_method",
        "n",
        "ess",
        "diagnostics",
    }
    assert {"ess", "max_weight", "mean_weight", "share_clipped"} <= set(e.diagnostics)
    empty = est.ips(np.empty(0), np.empty(0), np.empty(0))
    assert empty.n == 0 and np.isnan(empty.value)


def _random_log(seed: int, n: int, k: int):
    rng = np.random.default_rng(seed)
    return {
        "reward": rng.random((n, k)) * (rng.random((n, k)) < 0.5),
        "p_t": rng.uniform(0.05, 1.0, (n, k)),
        "p_l": rng.uniform(0.05, 1.0, (n, k)),
        "q": rng.random((n, k)),
        "m_t": rng.uniform(0.05, 1.0, (n, k, k)),
        "m_l": rng.uniform(0.05, 1.0, (n, k, k)),
        "action": rng.integers(0, 4, n),
        "pi_t": _softmax(rng.normal(size=(n, 4))),
        "pi_l": _softmax(rng.normal(size=(n, 4))),
        "q4": rng.random((n, 4)),
    }


def _all_estimates(d, rows) -> dict[str, est.Estimate]:
    r1, pt1, pl1 = d["reward"][rows, 0], d["p_t"][rows, 0], d["p_l"][rows, 0]
    theta = 1.0 / np.arange(1, d["reward"].shape[1] + 1)
    diag = np.arange(d["reward"].shape[1])
    return {
        "logged_mean": est.logged_mean(d["reward"][rows]),
        "replay": est.replay(r1, pt1 > 0.5),
        "ips": est.ips(r1, pt1, pl1),
        "clipped_ips": est.clipped_ips(r1, pt1, pl1, 3.0),
        "snips": est.snips(r1, pt1, pl1),
        "dm": est.direct_method(d["q"][rows, 0]),
        "dr": est.doubly_robust(r1, pt1, pl1, d["q"][rows, 0], d["q"][rows, -1], clip=5.0),
        "switch_dr": est.switch_dr(
            r1, d["action"][rows], d["pi_t"][rows], d["pi_l"][rows], d["q4"][rows], 3.0
        ),
        "mips": est.mips(r1, d["action"][rows], d["pi_t"][rows], d["pi_l"][rows], np.array([0, 0, 1, 1])),
        "slate_ips": est.slate_ips(d["reward"][rows], d["p_t"][rows], d["p_l"][rows]),
        "slate_ips_sn": est.slate_ips(d["reward"][rows], d["p_t"][rows], d["p_l"][rows], 4.0, True),
        "slate_iips": est.slate_iips(
            d["reward"][rows], d["m_t"][rows][:, diag, diag], d["m_l"][rows][:, diag, diag]
        ),
        "slate_pbm": est.slate_pbm(d["reward"][rows], d["m_t"][rows], d["m_l"][rows], theta),
        "slate_rips": est.slate_rips(d["reward"][rows], d["p_t"][rows], d["p_l"][rows], 4.0),
        "slate_rips_sn": est.slate_rips(d["reward"][rows], d["p_t"][rows], d["p_l"][rows], None, True),
        "slate_cascade_dr": est.slate_cascade_dr(
            d["reward"][rows], d["p_t"][rows], d["p_l"][rows], d["q"][rows], d["q"][rows] * 0.9
        ),
    }


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 2**31), st.integers(5, 60), st.integers(1, 4))
def test_estimates_do_not_depend_on_row_order(seed, n, k):
    d = _random_log(seed, n, k)
    perm = np.random.default_rng(seed + 1).permutation(n)
    a, b = _all_estimates(d, np.arange(n)), _all_estimates(d, perm)
    assert set(a) == set(b) and len(a) == 16
    for name in a:
        assert a[name].name == name
        assert b[name].value == pytest.approx(a[name].value, rel=1e-9, abs=1e-12), name
        assert b[name].se == pytest.approx(a[name].se, rel=1e-9, abs=1e-12), name
        assert b[name].ess == pytest.approx(a[name].ess, rel=1e-9), name
        assert b[name].ci_low <= b[name].value <= b[name].ci_high


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 2**31), st.integers(2, 60), st.integers(1, 4))
def test_importance_weighting_is_the_logged_mean_when_the_policies_coincide(seed, n, k):
    d = _random_log(seed, n, k)
    r, p, m = d["reward"], d["p_l"], d["m_l"]
    diag = np.arange(k)
    theta = 1.0 / np.arange(1, k + 1)
    on_policy = r.sum(axis=1).mean()
    same = [
        est.slate_ips(r, p, p),
        est.slate_ips(r, p, p, self_normalised=True),
        est.slate_rips(r, p, p),
        est.slate_rips(r, p, p, self_normalised=True),
        est.slate_iips(r, m[:, diag, diag], m[:, diag, diag]),
        est.slate_pbm(r, m, m, theta),
        est.slate_cascade_dr(r, p, p, np.zeros_like(r), np.zeros_like(r)),
    ]
    for e in same:
        assert e.value == pytest.approx(on_policy, rel=1e-9, abs=1e-12), e.name
        assert e.ess == pytest.approx(n) and e.diagnostics["max_weight"] == pytest.approx(1.0)
    first = r[:, 0]
    for e in (
        est.ips(first, p[:, 0], p[:, 0]),
        est.snips(first, p[:, 0], p[:, 0]),
        est.clipped_ips(first, p[:, 0], p[:, 0]),
    ):
        assert e.value == pytest.approx(first.mean(), rel=1e-9, abs=1e-12)
    q = d["q"][:, 0]
    assert est.doubly_robust(first, p[:, 0], p[:, 0], q, q).value == pytest.approx(
        first.mean(), rel=1e-9, abs=1e-12
    )
    assert est.mips(first, d["action"], d["pi_l"], d["pi_l"], np.array([0, 0, 1, 1])).value == pytest.approx(
        first.mean(), rel=1e-9, abs=1e-12
    )


def test_slate_estimators_reduce_to_each_other():
    d = _random_log(7, 200, 3)
    r, pt, pl, q = d["reward"], d["p_t"], d["p_l"], d["q"]
    # Cascade-DR with a zero model is reward-interaction IPS (Kiyohara et al. 2022, section 3.1)
    zero = np.zeros_like(r)
    assert est.slate_cascade_dr(r, pt, pl, zero, zero).value == pytest.approx(est.slate_rips(r, pt, pl).value)
    # one position: every slate estimator is IPS, and Cascade-DR is DR
    one = slice(0, 1)
    ips = est.ips(r[:, 0], pt[:, 0], pl[:, 0]).value
    assert est.slate_ips(r[:, one], pt[:, one], pl[:, one]).value == pytest.approx(ips)
    assert est.slate_rips(r[:, one], pt[:, one], pl[:, one]).value == pytest.approx(ips)
    dr = est.doubly_robust(r[:, 0], pt[:, 0], pl[:, 0], q[:, 0], q[:, 1]).value
    assert est.slate_cascade_dr(
        r[:, one], pt[:, one], pl[:, one], q[:, :1], q[:, 1:2]
    ).value == pytest.approx(dr)
    # the first position's weight is the same in the slate and the reward-interaction estimators
    assert est.slate_rips(r, pt, pl).diagnostics["ess_first_position"] == pytest.approx(
        est.effective_sample_size(pt[:, 0] / pl[:, 0])
    )


# --------------------------------------------------------------------------------------
# reward models
# --------------------------------------------------------------------------------------


def test_reward_models_recover_known_coefficients():
    rng = np.random.default_rng(0)
    x = np.column_stack([np.ones(20_000), rng.normal(size=(20_000, 3))])
    beta = np.array([-0.5, 1.0, -2.0, 0.5])
    y = x @ beta + rng.normal(scale=0.1, size=20_000)
    assert np.allclose(fit_ridge(x, y, l2=1e-6), beta, atol=0.01)
    assert np.allclose(fit_ridge(x, y, l2=1e-6, sample_weight=rng.uniform(0.5, 2, 20_000)), beta, atol=0.01)
    clicks = (rng.random(20_000) < 1 / (1 + np.exp(-x @ beta))).astype(float)
    assert np.allclose(fit_logistic(x, clicks, l2=1e-6), beta, atol=0.12)
    folds = fold_ids(101, 2, seed=3)
    assert sorted(np.bincount(folds).tolist()) == [50, 51] and np.array_equal(folds, fold_ids(101, 2, seed=3))


def test_cross_fitting_keeps_a_row_out_of_its_own_model():
    rng = np.random.default_rng(1)
    n, a = 400, 4
    feats = rng.normal(size=(n, a, 3))
    action = rng.integers(0, a, n)
    reward = (rng.random(n) < 0.4).astype(float)
    q = crossfit_q(feats, action, reward, "logistic", seed=0)
    assert q.shape == (n, a) and ((q > 0) & (q < 1)).all()
    folds = fold_ids(n, 2, seed=0)
    changed = reward.copy()
    changed[folds == 0] = 1.0 - changed[folds == 0]  # rewrite the rewards of fold 0 only
    q2 = crossfit_q(feats, action, changed, "logistic", seed=0)
    assert np.allclose(q2[folds == 0], q[folds == 0])  # fold 0 is scored by a model that never saw them
    assert not np.allclose(q2[folds == 1], q[folds == 1])
    ridge = crossfit_q(feats, action, reward, "ridge", seed=0)
    assert ridge.shape == (n, a)


def test_cascade_q_recursion_on_a_problem_with_a_known_answer():
    """Rewards that are exactly linear in the item's feature and independent across positions:
    Q_k(x, a) = f(a) + E_target[sum of later positions], which the backward fit must reproduce."""
    rng = np.random.default_rng(2)
    n, pool, k = 6000, 5, 2
    value = rng.uniform(0.1, 0.9, size=(n, pool))
    feats = np.stack([np.ones((n, pool)), value], axis=2)
    cfg = ExploreConfig(temperature=1.0, epsilon=0.2)
    scores = pp.ordinal_scores(rng.normal(size=(n, pool)))
    order, _ = pp.batch_sample_slates(scores, k, cfg, rng)
    _, cond = pp.batch_slate_propensities(scores, order, cfg, full=True)
    reward = np.take_along_axis(value, order, axis=1)  # noiseless
    q_logged, q_expected = crossfit_cascade_q(feats, order, reward, cond, l2=1e-8)
    last = k - 1
    assert np.allclose(q_logged[:, last], reward[:, last], atol=1e-5)
    assert np.allclose(q_expected[:, last], (cond[:, last] * value).sum(axis=1), atol=1e-5)
    # Q_1 = own value + expected value of position 2 under the policy; on average over the log that
    # is the policy's own value, because the log was made by the same policy
    assert q_logged[:, 0].mean() == pytest.approx(reward.sum(axis=1).mean(), abs=0.01)
    assert q_expected[:, 0].mean() == pytest.approx(reward.sum(axis=1).mean(), abs=0.01)


# --------------------------------------------------------------------------------------
# slates in the simulator: which estimator survives which behaviour (SIMULATED DATA)
# --------------------------------------------------------------------------------------

K, M, REPS, ROWS = 3, 8, 12, 4000
LOGGING = ExploreConfig(temperature=4.0, epsilon=0.4)
TARGET = ExploreConfig(temperature=2.0, epsilon=0.1)
# a high click rate, so that interactions between positions are large enough to see in 48,000 requests
HOT = {"intercept": -1.0}


@pytest.fixture(scope="module")
def world() -> World:
    return World.synthetic(seed=0)


def _bench(world, variant="base", overrides=None, pool=None, wrong_temperature=None, k=K):
    """z-score of every estimator's mean error over REPS independent logs, and the last log's estimates."""
    extra = {} if pool is None else {"pool": pool, "pool_per_slot": 1.0}
    logging = SlatePolicy(popularity_scorer(world.public), replace(LOGGING, **extra), k, "popular")
    target = SlatePolicy(category_scorer(world.public), replace(TARGET, **extra), k, "category")
    env = make_env(
        world,
        variant,
        n_users=ROWS,
        slate_size=k,
        n_candidates=M,
        behavior_overrides={**HOT, **(overrides or {})},
    )
    truth, truth_se = policy_value(env, target, 120_000, seed=777)
    values: dict[str, list[float]] = {}
    for rep in range(REPS):
        log = collect_log(env, logging, ROWS, seed=100 + rep, targets=[target], audit=rep == 0)
        if wrong_temperature is not None:
            wrong = replace(log.explore, temperature=wrong_temperature)
            log = replace(
                log, explore=wrong, propensity=pp.batch_slate_propensities(log.scores, log.order, wrong)
            )
        last = (single_estimates if k == 1 else slate_estimates)(log, target, world.public)
        for name, e in last.items():
            values.setdefault(name, []).append(e.value)
    z, bias = {}, {}
    for name, v in values.items():
        arr = np.asarray(v)
        bias[name] = float(arr.mean() - truth)
        z[name] = bias[name] / float(np.sqrt(arr.var(ddof=1) / REPS + truth_se**2))
    return z, bias, last


def test_position_based_world_every_slate_estimator_is_unbiased(world):
    z, _, last = _bench(world)
    assert set(last) == set(SLATE_ESTIMATORS)
    for name in ("slate_ips", "slate_iips", "slate_pbm", "slate_rips", "slate_cascade_dr"):
        assert abs(z[name]) < Z_OK, (name, z[name])
    for name in ("slate_ips_sn", "slate_rips_sn"):  # consistent rather than unbiased
        assert abs(z[name]) < Z_OK, (name, z[name])
    assert z["logged_mean"] < -Z_BAD  # the log's own mean is the value of the logging policy
    e = last["slate_ips"]
    assert e.diagnostics["first_position_unsupported_mass"] == 0.0
    assert (
        last["slate_rips"].ess < ROWS
        and last["slate_ips"].ess <= last["slate_rips"].diagnostics["ess_first_position"]
    )


def test_cascade_world_breaks_the_position_independent_estimators(world):
    """Li et al. (2018): IIPS and PBM-IPS assume a position's clicks depend on its own item only.
    McInerney et al. (2020) and Kiyohara et al. (2022): RIPS and Cascade-DR allow the items above."""
    z, _, _ = _bench(world, "cascade", {"cascade_skip": 0.6, "cascade_click": 0.3})
    for name in ("slate_iips", "slate_pbm"):
        assert abs(z[name]) > Z_BAD, (name, z[name])
    for name in ("slate_ips", "slate_rips", "slate_cascade_dr"):
        assert abs(z[name]) < Z_OK, (name, z[name])


def test_single_choice_world_leaves_only_slate_ips_unbiased(world):
    z, _, _ = _bench(world, "single_choice")
    for name in ("slate_iips", "slate_pbm", "slate_rips", "slate_cascade_dr"):
        assert abs(z[name]) > Z_BAD, (name, z[name])
    assert abs(z["slate_ips"]) < Z_OK and abs(z["slate_ips_sn"]) < Z_OK


def test_missing_support_biases_importance_weighting_downward(world):
    """Each policy can show only the top 4 of its own ranking. Rewards are non-negative, so the
    slates the log could never contain are simply missing from every weighted sum."""
    z, _, last = _bench(world, pool=4)
    assert last["slate_ips"].diagnostics["first_position_unsupported_mass"] > 0.05
    for name in ("slate_ips", "slate_iips", "slate_pbm", "slate_rips"):
        assert z[name] < -Z_BAD, (name, z[name])


def test_wrong_propensities_bias_and_self_normalisation_absorbs_part_of_it(world):
    z, bias, _ = _bench(world, wrong_temperature=LOGGING.temperature * 0.5)
    for name in ("slate_ips", "slate_iips", "slate_pbm", "slate_rips"):
        assert abs(z[name]) > Z_BAD, (name, z[name])
    assert abs(bias["slate_rips_sn"]) < 0.5 * abs(bias["slate_rips"])
    assert abs(bias["slate_ips_sn"]) < 0.5 * abs(bias["slate_ips"])


def test_one_item_slates_in_the_simulator(world):
    z, _, last = _bench(world, k=1)
    assert set(last) == set(SINGLE_ESTIMATORS)
    for name in ("ips", "snips", "dr", "switch_dr"):
        assert abs(z[name]) < Z_OK, (name, z[name])
    assert z["logged_mean"] < -Z_BAD
    assert last["dr"].se < last["ips"].se  # the reward model removes variance
    with pytest.raises(ValueError):
        single_estimates(
            collect_log(make_env(world, n_users=50, slate_size=2), _two_slot(world), 50),
            _two_slot(world),
            world.public,
        )


def _two_slot(world) -> SlatePolicy:
    return SlatePolicy(popularity_scorer(world.public), LOGGING, 2, "popular")
