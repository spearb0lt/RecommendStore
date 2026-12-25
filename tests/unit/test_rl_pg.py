"""R1: the off-policy policy gradients against closed forms on problems small enough to enumerate.

NumPy only: these tests run without torch.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from reco.explore.sampler import ExploreConfig
from reco.rl import policy_gradient as pg
from reco.sim.logs import collect_log
from reco.sim.policies import SlatePolicy, category_scorer
from reco.sim.variants import make_env
from reco.sim.world import World

N_CTX, N_ACT, N_FEAT = 6, 5, 3


def _problem(seed: int = 0):
    """Six contexts, five actions, a known reward table and a known logging policy."""
    rng = np.random.default_rng(seed)
    feats = rng.normal(size=(N_CTX, N_ACT, N_FEAT))
    reward = rng.uniform(0.05, 0.9, size=(N_CTX, N_ACT))
    beta = rng.dirichlet(np.full(N_ACT, 2.0), size=N_CTX)
    return feats, reward, beta


def _draw(feats, reward, beta, n, rng):
    ctx = rng.integers(0, N_CTX, n)
    action = (rng.random(n)[:, None] > np.cumsum(beta[ctx], axis=1)).sum(axis=1).clip(max=N_ACT - 1)
    r = (rng.random(n) < reward[ctx, action]).astype(np.float64)
    return ctx, feats[ctx], action, r, beta[ctx, action]


def _numeric_gradient(fn, w, eps=1e-6):
    g = np.zeros_like(w)
    for j in range(len(w)):
        step = np.zeros_like(w)
        step[j] = eps
        g[j] = (fn(w + step) - fn(w - step)) / (2 * eps)
    return g


@pytest.mark.parametrize("method", pg.METHODS)
def test_gradient_is_the_gradient_of_its_objective(method):
    feats, reward, beta = _problem()
    rng = np.random.default_rng(1)
    _, x, a, r, p = _draw(feats, reward, beta, 400, rng)
    q = rng.uniform(0, 1, size=(400, N_ACT))
    w = rng.normal(size=N_FEAT) * 0.5
    g, diag = pg.gradient(w, x, a, r, p, method, k=3, q=q, clip=None)
    numeric = _numeric_gradient(lambda v: pg.objective(v, x, a, r, p, method, k=3, q=q), w)
    assert np.allclose(g, numeric, atol=1e-6)
    assert 0 < diag["ess"] <= 400 + 1e-9


@pytest.mark.parametrize(("method", "k"), [("ips", 1), ("dr", 1), ("topk", 3)])
def test_gradient_is_unbiased_for_the_exact_gradient_of_the_true_value(method, k):
    """Known answer: the gradient of V_K(theta) = mean_x sum_a alpha(a|x) r(x, a) in closed form.

    The estimate is averaged over 60 independent logs; it must agree with the exact gradient within
    four standard errors in every coordinate, and the standard error must be small enough for the
    comparison to mean something. The reward model handed to the doubly robust gradient is wrong on
    purpose.
    """
    feats, reward, beta = _problem()
    w = np.array([0.4, -0.3, 0.2])
    exact = pg.exact_gradient(w, feats[np.arange(N_CTX)], reward, k=k)
    rng = np.random.default_rng(7)
    wrong_q = np.random.default_rng(3).uniform(0, 1, size=(N_CTX, N_ACT))
    reps = []
    for _ in range(60):
        ctx, x, a, r, p = _draw(feats, reward, beta, 4000, rng)
        reps.append(pg.gradient(w, x, a, r, p, method, k=k, q=wrong_q[ctx], clip=None)[0])
    reps = np.array(reps)
    mean, se = reps.mean(axis=0), reps.std(axis=0, ddof=1) / np.sqrt(len(reps))
    assert np.all(se < 0.25 * np.abs(exact).max())
    assert np.all(np.abs(mean - exact) < 4 * se), (mean, exact, se)


def test_capped_weights_bias_the_gradient():
    """The cap of Chen et al. section 4.4 trades bias for variance: with a low cap the expectation moves."""
    feats, reward, beta = _problem()
    w = np.array([1.5, -1.0, 0.8])
    exact = pg.exact_gradient(w, feats, reward)
    rng = np.random.default_rng(5)
    _, x, a, r, p = _draw(feats, reward, beta, 300_000, rng)
    capped, diag = pg.gradient(w, x, a, r, p, "ips", clip=1.0)
    free, _ = pg.gradient(w, x, a, r, p, "ips", clip=None)
    assert diag["share_clipped"] > 0.05
    assert np.linalg.norm(capped - exact) > 3 * np.linalg.norm(free - exact)


def test_lambda_k_closed_form_and_inclusion_probability():
    pi = np.linspace(0.01, 0.95, 12)
    for k in (1, 2, 5, 16):
        eps = 1e-6
        numeric = (pg.inclusion_probability(pi + eps, k) - pg.inclusion_probability(pi - eps, k)) / (2 * eps)
        assert np.allclose(pg.lambda_k(pi, k), numeric, atol=1e-6)
    assert np.allclose(pg.lambda_k(pi, 1), 1.0)  # K = 1 is the standard correction
    assert np.all(np.diff(pg.lambda_k(pi, 5)) < 0)  # a likely item is pushed less
    # alpha is the chance of appearing among K independent draws
    rng = np.random.default_rng(0)
    probs = np.array([0.5, 0.3, 0.15, 0.05])
    draws = rng.choice(4, size=(200_000, 3), p=probs)
    seen = np.array([(draws == a).any(axis=1).mean() for a in range(4)])
    assert np.allclose(seen, pg.inclusion_probability(probs, 3), atol=0.004)


def test_top_k_objective_spreads_probability_over_several_good_items():
    """With two nearly equal good actions the K = 1 optimum piles onto one of them; the Top-K optimum
    keeps both likely, and is worth more when three items are shown."""
    feats = np.eye(4)[None, :, :]  # one context, one weight per action
    reward = np.array([[0.50, 0.48, 0.05, 0.02]])

    def ascend(k):
        w = np.zeros(4)
        for _ in range(4000):
            w = w + 0.5 * pg.exact_gradient(w, feats, reward, k=k)
        return w

    w1, w3 = ascend(1), ascend(3)
    p1, p3 = pg.softmax_probs(feats, w1)[0], pg.softmax_probs(feats, w3)[0]
    assert p1[0] > 0.8
    assert p3[1] > 0.25
    assert p3[0] < p1[0]
    assert pg.exact_value(w3, feats, reward, k=3) > pg.exact_value(w1, feats, reward, k=3) + 0.02


def test_training_finds_the_best_action_from_logged_data():
    feats = np.repeat(np.eye(N_ACT)[None], N_CTX, axis=0)  # theta is one logit per action
    reward = np.tile(np.array([0.1, 0.2, 0.7, 0.3, 0.1]), (N_CTX, 1))
    beta = np.full((N_CTX, N_ACT), 1.0 / N_ACT)
    rng = np.random.default_rng(0)
    _, x, a, r, p = _draw(feats, reward, beta, 20_000, rng)
    for method in ("ips", "snips", "dr"):
        q = np.full((len(a), N_ACT), 0.3)
        res = pg.train(x, a, r, p, pg.PGConfig(method=method, steps=300, lr=0.1, l2=0.0), q=q)
        probs = pg.softmax_probs(feats, res.w)[0]
        assert probs.argmax() == 2, method
        assert pg.exact_value(res.w, feats, reward) > 0.6, method
        assert res.history[-1]["objective"] >= res.history[0]["objective"] - 1e-9


def test_plackett_luce_propensities_are_a_distribution_and_match_the_sampler():
    probs = np.array([[0.4, 0.3, 0.2, 0.1]])
    total = 0.0
    for order in itertools.permutations(range(4), 2):
        total += float(np.prod(pg.plackett_luce_propensities(probs, np.array([order]))))
    assert total == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    big = np.repeat(probs, 100_000, axis=0)
    order, prop = pg.sample_plackett_luce(big, 2, rng)
    assert np.allclose(prop, pg.plackett_luce_propensities(big, order))
    assert np.allclose(np.bincount(order[:, 0], minlength=4) / len(order), probs[0], atol=0.006)
    assert (order[:, 0] != order[:, 1]).all()


def test_learned_policy_beats_the_logging_policy_in_the_simulator():
    """End to end on a small SIMULATED world: one-slot logs with exact propensities, IPS gradient,
    true value from the behaviour model. The held-out IPS estimate must cover the truth."""
    from reco.ope import estimators as est

    world = World.synthetic(n_items=400, seed=0)
    env = make_env(world, "base", n_users=2000, slate_size=1, n_candidates=12)
    logger = SlatePolicy(category_scorer(world.public), ExploreConfig(temperature=4.0, epsilon=0.3), 1)
    train_log = collect_log(env, logger, 30_000, seed=1)
    feats = pg.policy_features(train_log.obs(), world.public)
    res = pg.train(
        feats,
        train_log.order[:, 0],
        train_log.reward[:, 0],
        train_log.propensity[:, 0],
        pg.PGConfig(method="ips", steps=300, lr=0.05),
    )
    policy = pg.SoftmaxSlatePolicy(world.public, res.w, k=1)
    truth, se = pg.true_single_slot_value(env, policy, 40_000, seed=99)
    assert truth > float(train_log.reward.mean()) + 5 * se

    test_log = collect_log(env, logger, 30_000, seed=2)
    probs = policy.probs(test_log.obs())
    p_target = probs[np.arange(len(test_log)), test_log.order[:, 0]]
    estimate = est.ips(test_log.reward[:, 0], p_target, test_log.propensity[:, 0])
    assert abs(estimate.value - truth) < 4 * np.hypot(estimate.se, se)
    assert estimate.ess < len(test_log)

    # the same theta served through the exploration layer is an ordinary SlatePolicy
    served = SlatePolicy(pg.LearnedScorer(world.public, res.w), ExploreConfig(), 3, "pg")
    obs = make_env(world, "base", n_users=64, slate_size=3, n_candidates=12).reset(seed=0)
    decision = served.act(obs, np.random.default_rng(0))
    assert decision.items.shape == (64, 3)
    assert np.all(decision.propensity > 0)
