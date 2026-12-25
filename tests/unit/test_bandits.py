"""Bandits B1 to B5 and the live policy-selection bandit. Simulator results are SIMULATED DATA.

Learning tests use fixed seeds and compare against a policy that cannot learn; the margins asserted
are several times smaller than the measured gaps, so they are checks of "learns at all", not of a rate.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reco.bandits import arms as arms_mod
from reco.bandits import experiments as ex
from reco.bandits import live
from reco.bandits.bundle import DEFAULT_LEVELS, BundleDemand, DiscountBandit, FixedDiscount
from reco.bandits.linear import EmbeddingFeatures, LinGreedy, LinTS, LinUCB, history_embeddings
from reco.bandits.policy_selection import PolicySelector, UniformSelector
from reco.explore.sampler import ExploreConfig, position_probabilities, rank_logits
from reco.sim.world import World

ARMS = ["for_you", "rp3beta", "popular"]


@pytest.fixture(scope="module")
def world() -> World:
    return World.synthetic(seed=0)


# --------------------------------------------------------------------------------------
# live policy-selection bandit: pure functions
# --------------------------------------------------------------------------------------

arm_counts = st.lists(
    st.tuples(st.floats(0, 500, allow_nan=False), st.floats(0, 500, allow_nan=False)), min_size=2, max_size=6
)


def _state(counts, algorithm="thompson") -> dict:
    state = live.new_state([f"p{i}" for i in range(len(counts))], algorithm)
    for (s, f), arm in zip(counts, state["arms"].values(), strict=True):
        arm["s"], arm["f"], arm["log_w"], arm["pulls"] = s, f, (s - f) / 50.0, int(s + f)
    return state


@settings(max_examples=40, deadline=None)
@given(arm_counts, st.sampled_from(live.ALGORITHMS), st.floats(0.0, 0.5), st.floats(0, 0.999999))
def test_probabilities_sum_to_one_respect_the_floor_and_are_what_choose_uses(counts, algorithm, floor, u):
    state = _state(counts, algorithm)
    before = copy.deepcopy(state)
    probs = live.probabilities(state, floor, n_draws=500)
    k = len(counts)
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-12)
    assert min(probs.values()) >= min(floor, 1.0 / k) - 1e-12  # never a deterministic policy
    assert probs == live.probabilities(state, floor, n_draws=500)  # a function of the state alone
    choice = live.choose(state, u=u, floor=floor, n_draws=500)
    assert choice.probabilities == probs and choice.propensity == probs[choice.arm] > 0
    assert state == before  # nothing was mutated


def test_logged_propensity_is_the_frequency_the_arm_is_drawn_with():
    state = _state([(40, 60), (55, 45), (10, 90)])
    probs = live.probabilities(state)
    n = 20_000
    picks = [live.choose(state, u=(i + 0.5) / n).arm for i in range(0, n, 20)]  # an even grid of u
    freq = {a: picks.count(a) / len(picks) for a in probs}
    assert all(abs(freq[a] - probs[a]) < 2e-3 for a in probs)
    rng_choice = live.choose(state, rng=np.random.default_rng(0))
    assert rng_choice.arm in probs
    with pytest.raises(ValueError):
        live.choose(state)


def test_update_is_pure_and_follows_the_stated_rules():
    state = live.new_state(ARMS)
    frozen = copy.deepcopy(state)
    after = live.update(state, "rp3beta", 1.0)
    assert state == frozen and after is not state
    assert after["arms"]["rp3beta"] == {"s": 1.0, "f": 0.0, "log_w": 0.0, "pulls": 1}
    assert after["updates"] == 1
    # a fractional reward is a fractional success; trial_u turns it into a Bernoulli trial
    half = live.update(state, "popular", 0.25)
    assert (half["arms"]["popular"]["s"], half["arms"]["popular"]["f"]) == (0.25, 0.75)
    assert live.update(state, "popular", 0.25, trial_u=0.1)["arms"]["popular"]["s"] == 1.0
    assert live.update(state, "popular", 0.25, trial_u=0.9)["arms"]["popular"]["f"] == 1.0
    # discounting multiplies every arm's evidence, then adds the new observation
    seeded = _state([(10, 30), (20, 20), (5, 5)])
    d = live.update(seeded, "p0", 1.0, discount=0.9)
    assert d["arms"]["p0"]["s"] == pytest.approx(10 * 0.9 + 1) and d["arms"]["p0"]["f"] == pytest.approx(27)
    assert d["arms"]["p1"]["s"] == pytest.approx(18) and d["arms"]["p2"]["f"] == pytest.approx(4.5)
    assert live.decay(seeded, 0.5)["arms"]["p1"] == {"s": 10.0, "f": 10.0, "log_w": 0.0, "pulls": 40}
    assert live.half_life_to_discount(700) ** 700 == pytest.approx(0.5)
    for bad in (
        {"reward": 1.5},
        {"reward": -0.1},
        {"reward": 0.5, "discount": 0.0},
        {"reward": 0.5, "discount": 1.1},
    ):
        with pytest.raises(ValueError):
            live.update(state, "popular", **bad)
    with pytest.raises(KeyError):
        live.update(state, "nope", 1.0)
    with pytest.raises(ValueError):
        live.new_state(["a", "a"])
    with pytest.raises(ValueError):
        live.new_state(ARMS, "ucb")


def test_exp3_update_matches_the_published_rule():
    """Auer et al. (2002), Figure 1: w_i <- w_i exp(gamma x_hat_i / K) with x_hat_i = x_i / p_i."""
    state = live.new_state(ARMS, "exp3", gamma=0.2)
    p = live.probabilities(state, floor=0.0)
    assert all(v == pytest.approx(1 / 3) for v in p.values())
    after = live.update(state, "popular", 1.0, propensity=p["popular"])
    assert after["arms"]["popular"]["log_w"] == pytest.approx(0.2 * (1.0 / (1 / 3)) / 3)
    assert after["arms"]["for_you"]["log_w"] == 0.0
    w = np.exp([after["arms"][a]["log_w"] for a in ARMS])
    expected = (1 - 0.2) * w / w.sum() + 0.2 / 3
    got = live.probabilities(after, floor=0.0)
    assert [got[a] for a in ARMS] == pytest.approx(expected.tolist())
    with pytest.raises(ValueError):
        live.update(state, "popular", 1.0)  # Exp3 cannot update without the propensity
    # the floor is honoured by raising gamma when it is the smaller of the two
    floored = live.probabilities(_state([(400, 0), (0, 400), (0, 400)], "exp3"), floor=0.1)
    assert min(floored.values()) >= 0.1 - 1e-12


def test_state_round_trips_through_bandit_state_rows():
    state = live.new_state(ARMS, prior_alpha=2.0, prior_beta=3.0)
    for i in range(30):
        state = live.update(state, ARMS[i % 3], float(i % 2), discount=0.99)
    rows = live.to_rows(state, "home_bandit")
    assert [r["arm"] for r in rows] == ARMS and {r["policy_id"] for r in rows} == {"home_bandit"}
    assert all(set(r) == {"policy_id", "arm", "params", "pulls"} for r in rows)
    json.dumps(rows)  # the params column is JSON
    assert live.from_rows(rows, ARMS) == state
    # rows may come back in any order; an arm without a row starts from the prior; a stale row is ignored
    grown = live.from_rows(rows[::-1][:2], [*ARMS, "new_policy"])
    assert grown["arms"]["new_policy"] == {"s": 0.0, "f": 0.0, "log_w": 0.0, "pulls": 0}
    assert grown["arms"]["popular"] == state["arms"]["popular"] and grown["prior"] == [2.0, 3.0]
    shrunk = live.from_rows(rows, ["popular"])
    assert list(shrunk["arms"]) == ["popular"]
    synced = live.sync_arms(state, ["popular", "ease"])
    assert (
        list(synced["arms"]) == ["popular", "ease"] and synced["arms"]["popular"] == state["arms"]["popular"]
    )
    assert live.from_rows([], ARMS) == live.new_state(ARMS)


def test_rows_fit_the_bandit_state_table():
    models = pytest.importorskip("recoapi.models")
    columns = set(models.BanditState.__table__.columns.keys())
    rows = live.to_rows(live.new_state(ARMS), "home_bandit")
    assert all(set(r) <= columns for r in rows)
    keys = {c.name for c in models.BanditState.__table__.primary_key.columns}
    assert keys == {"policy_id", "arm"}  # one row per (bandit, arm), which is what to_rows writes


def test_reward_from_outcome_events():
    assert live.reward_from_outcomes(["seen"]) == 0.0
    assert live.reward_from_outcomes(["seen", "click", "click"]) == 1.0
    assert live.reward_from_outcomes(["click"], "conversion") == pytest.approx(1 / 9)
    assert live.reward_from_outcomes(["click", "add_to_cart", "purchase"], "conversion") == pytest.approx(1.0)
    assert 0.0 <= live.reward_from_outcomes(["purchase", "dwell", "wishlist"], "conversion") <= 1.0
    with pytest.raises(KeyError):
        live.reward_from_outcomes(["click"], "revenue")


def _play(state: dict, rates, n: int, seed: int, discount: float = 1.0, batch: int = 25) -> dict:
    """Serve n requests against Bernoulli arms, applying rewards in batches as a periodic job would."""
    rng = np.random.default_rng(seed)
    names = list(state["arms"])
    for _ in range(n // batch):
        chosen = [live.choose(state, u=float(rng.random()), n_draws=1000) for _ in range(batch)]
        rewards = [float(rng.random() < rates[names.index(c.arm)]) for c in chosen]
        state = live.update_many(
            state, [c.arm for c in chosen], rewards, [c.propensity for c in chosen], discount
        )
    return state


@pytest.mark.parametrize("algorithm", live.ALGORITHMS)
def test_live_bandit_finds_the_best_policy_and_keeps_the_floor(algorithm):
    state = _play(live.new_state(ARMS, algorithm, gamma=0.2), [0.05, 0.30, 0.10], 3000, seed=0)
    probs = live.probabilities(state, floor=0.05)
    assert max(probs, key=probs.get) == "rp3beta"
    assert min(probs.values()) >= 0.05 - 1e-12
    if algorithm == "thompson":
        assert probs["rp3beta"] == pytest.approx(0.90, abs=0.01)  # everything the floor leaves
        summary = live.posterior_summary(state)
        assert summary["rp3beta"]["low"] < 0.30 < summary["rp3beta"]["high"]
        assert sum(s["pulls"] for s in summary.values()) == 3000 == state["updates"]
    else:
        assert probs["rp3beta"] > 0.6


def test_discounting_lets_the_bandit_follow_a_change():
    before, after = [0.30, 0.05, 0.05], [0.05, 0.30, 0.05]
    final = {}
    for name, discount in (("plain", 1.0), ("discounted", live.half_life_to_discount(300))):
        state = _play(live.new_state(ARMS), before, 4000, seed=1, discount=discount)
        assert max(live.probabilities(state).items(), key=lambda kv: kv[1])[0] == "for_you"
        final[name] = live.probabilities(_play(state, after, 1000, seed=2, discount=discount))
    assert final["discounted"]["rp3beta"] > 0.8
    assert final["discounted"]["rp3beta"] > final["plain"]["rp3beta"] + 0.2
    # the discounted state holds a bounded amount of evidence: about one half-life divided by ln 2
    weight = sum(
        a["s"] + a["f"] for a in _play(live.new_state(ARMS), before, 4000, 1, 0.9977)["arms"].values()
    )
    assert weight == pytest.approx(1 / (1 - 0.9977), rel=0.05)


def test_update_many_is_sequential_update():
    state = _state([(3, 4), (1, 1), (0, 2)])
    arms, rewards = ["p0", "p2", "p0", "p1"], [1.0, 0.0, 0.5, 1.0]
    step = state
    for a, r in zip(arms, rewards, strict=True):
        step = live.update(step, a, r, discount=0.95)
    assert live.update_many(state, arms, rewards, discount=0.95) == step


def test_policy_selector_batches_are_the_live_update():
    rng = np.random.default_rng(0)
    idx = rng.integers(0, 3, 200)
    rewards = rng.random(200)
    fast = PolicySelector(ARMS, discount=0.99)
    fast.update(idx, rewards, np.full(200, 1 / 3))
    slow = live.update_many(live.new_state(ARMS), [ARMS[i] for i in idx], rewards, discount=0.99)
    for a in ARMS:
        assert fast.state["arms"][a]["s"] == pytest.approx(slow["arms"][a]["s"])
        assert fast.state["arms"][a]["f"] == pytest.approx(slow["arms"][a]["f"])
        assert fast.state["arms"][a]["pulls"] == slow["arms"][a]["pulls"]
    assert fast.state["updates"] == slow["updates"] == 200
    picks, prop = fast.assign(5000, np.random.default_rng(1))
    p = fast.probabilities()
    assert p.sum() == pytest.approx(1.0) and np.allclose(prop, p[picks])
    assert np.abs(np.bincount(picks, minlength=3) / 5000 - p).max() < 0.03
    even = UniformSelector(ARMS)
    even.update(idx, rewards, np.full(200, 1 / 3))
    assert np.allclose(even.probabilities(), 1 / 3) and even.state["updates"] == 0


# --------------------------------------------------------------------------------------
# B1: a fixed set of arms
# --------------------------------------------------------------------------------------


def _arm_regret(
    policy: arms_mod.ArmPolicy, mu: np.ndarray, rounds: int = 400, batch: int = 20, seed: int = 0
) -> float:
    rng = np.random.default_rng(seed)
    regret = 0.0
    for _ in range(rounds):
        chosen = policy.select(rng, batch)
        policy.update(chosen, (rng.random(batch) < mu[chosen]).astype(float))
        regret += float((mu.max() - mu[chosen]).sum())
    return regret


def test_arm_bandits_beat_uniform_play():
    mu = np.array([0.05, 0.10, 0.30, 0.12, 0.08, 0.02])
    uniform = _arm_regret(arms_mod.UniformArms(6), mu)
    assert uniform == pytest.approx(8000 * (0.30 - mu.mean()), rel=0.1)
    for policy in (arms_mod.BernoulliTS(6), arms_mod.UCB1(6), arms_mod.EpsilonGreedy(6, 0.1)):
        assert _arm_regret(policy, mu) < 0.5 * uniform, policy.name
        assert policy.pulls.sum() == 8000 and policy.pulls.argmax() == 2
    ts = arms_mod.BernoulliTS(6)
    _arm_regret(ts, mu)
    probs = ts.action_probs(np.random.default_rng(1), 5000)
    assert probs.sum() == pytest.approx(1.0) and probs.argmax() == 2


def test_ucb1_index_is_the_published_one():
    """Auer, Cesa-Bianchi, Fischer (2002), Figure 1: each arm once, then mean + sqrt(2 ln n / n_j)."""
    ucb = arms_mod.UCB1(3)
    rng = np.random.default_rng(0)
    assert sorted(ucb.select(rng, 3).tolist()) == [0, 1, 2]
    ucb.update(np.array([0, 1, 2, 0, 0]), np.array([1.0, 0.0, 1.0, 0.0, 0.0]))
    index = np.array([1 / 3, 0.0, 1.0]) + np.sqrt(2 * np.log(5) / np.array([3.0, 1.0, 1.0]))
    assert ucb.select(rng, 4).tolist() == [int(index.argmax())] * 4


def test_ranker_policies_are_the_exploration_layer():
    scores = np.array([0.3, 2.0, -1.0, 0.9, 0.1])
    eps = arms_mod.ranker_distribution(scores, arms_mod.epsilon_greedy_config(0.1))
    assert eps.sum() == pytest.approx(1.0)
    assert eps[1] == pytest.approx(0.9 + 0.1 / 5) and np.allclose(np.delete(eps, 1), 0.1 / 5)
    soft_cfg = arms_mod.softmax_config(2.0)
    soft = arms_mod.ranker_distribution(scores, soft_cfg)
    expected = position_probabilities(
        rank_logits(scores, soft_cfg.temperature), np.ones(5, dtype=bool), soft_cfg.epsilon
    )
    assert np.allclose(soft, expected)
    assert (np.argsort(-soft) == np.argsort(-scores)).all() and soft.min() > 0
    assert isinstance(soft_cfg, ExploreConfig)
    fixed = arms_mod.FixedDistribution(soft, "softmax")
    picks = fixed.select(np.random.default_rng(0), 40_000)
    assert np.abs(np.bincount(picks, minlength=5) / 40_000 - soft).max() < 0.01


def test_ranker_policies_plug_into_the_simulator(world):
    from reco.sim.logs import collect_log
    from reco.sim.policies import popularity_scorer
    from reco.sim.variants import make_env

    env = make_env(world, "base", n_users=500, slate_size=1, n_candidates=8)
    for policy in (
        arms_mod.epsilon_greedy_policy(popularity_scorer(world.public), 0.2),
        arms_mod.softmax_policy(popularity_scorer(world.public), 1.5),
    ):
        log = collect_log(env, policy, 2000, seed=0)  # audited against reco.explore.sampler
        assert log.audit_max_diff < 1e-9 and log.k == 1
    greedy = collect_log(
        env, arms_mod.epsilon_greedy_policy(popularity_scorer(world.public), 0.2), 4000, seed=1
    )
    top = greedy.order[:, 0] == greedy.scores.argmax(axis=1)
    assert top.mean() == pytest.approx(0.8 + 0.2 / 8, abs=0.03)
    assert np.allclose(greedy.propensity[top, 0], 0.8 + 0.2 / 8)


def test_replay_of_a_fixed_policy_on_uniform_logs():
    rng = np.random.default_rng(0)
    mu = np.array([0.1, 0.5, 0.3, 0.2])
    actions = rng.integers(0, 4, 30_000)
    rewards = (rng.random(30_000) < mu[actions]).astype(float)
    probs = np.array([0.1, 0.6, 0.2, 0.1])
    out = arms_mod.replay_evaluate(
        arms_mod.FixedDistribution(probs), actions, rewards, np.random.default_rng(1)
    )
    assert out["events"] == 30_000 and out["matched"] == pytest.approx(7500, rel=0.05)
    assert out["clicks"] == pytest.approx(out["value"] * out["matched"])
    assert abs(out["value"] - float(probs @ mu)) < 4.5 * out["se"]
    learner = arms_mod.replay_evaluate(arms_mod.BernoulliTS(4), actions, rewards, np.random.default_rng(2))
    assert learner["value"] > float(mu.mean()) + 0.1  # it learned which arm pays
    assert all(isinstance(v, (int, float)) for v in learner.values())


# --------------------------------------------------------------------------------------
# B2 and B3: linear bandits
# --------------------------------------------------------------------------------------


def test_linear_bandit_statistics_and_linucb_choice():
    """Chu et al. (2011), Algorithm 1: A = I + sum x x', b = sum r x, play argmax theta.x + alpha sqrt(x' A^-1 x)."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 4))
    r = rng.random(50)
    bandit = LinUCB(4, alpha=0.7)
    bandit.update(x[:20], r[:20])
    bandit.update(x[20:], r[20:])
    assert np.allclose(bandit.A, np.eye(4) + x.T @ x) and np.allclose(bandit.b, x.T @ r) and bandit.n == 50
    assert np.allclose(bandit.theta, np.linalg.solve(np.eye(4) + x.T @ x, x.T @ r))
    feats = rng.normal(size=(30, 6, 4))
    a_inv = np.linalg.inv(bandit.A)
    ucb = feats @ bandit.theta + 0.7 * np.sqrt(np.einsum("bmf,fg,bmg->bm", feats, a_inv, feats))
    assert np.array_equal(bandit.select(feats, rng), ucb.argmax(axis=1))


def test_linear_bandits_learn_a_linear_reward():
    theta = np.array([0.0, 1.5, -1.0, 0.5])

    def run(bandit, seed=0, rounds=60, batch=50) -> float:
        rng = np.random.default_rng(seed)
        prng = np.random.default_rng(seed + 1)
        regret, rows = 0.0, np.arange(batch)
        for _ in range(rounds):
            feats = np.concatenate([np.ones((batch, 8, 1)), rng.normal(size=(batch, 8, 3))], axis=2)
            p = 1 / (1 + np.exp(-(feats @ theta - 1.0)))
            chosen = rng.integers(0, 8, batch) if bandit is None else bandit.select(feats, prng)
            if bandit is not None:
                bandit.update(feats[rows, chosen], (rng.random(batch) < p[rows, chosen]).astype(float))
            regret += float((p.max(axis=1) - p[rows, chosen]).sum())
        return regret

    random_regret = run(None)
    for bandit in (LinUCB(4, 0.5), LinTS(4, 0.25), LinGreedy(4, 0.05)):
        assert run(bandit) < 0.4 * random_regret, bandit.name
        direction = bandit.theta[1:] / np.linalg.norm(bandit.theta[1:])
        assert direction @ (theta[1:] / np.linalg.norm(theta[1:])) > 0.95
    a, b = LinTS(4, 0.25), LinTS(4, 0.25)
    assert run(a, seed=5) == run(b, seed=5)  # seeded


def test_embedding_features_for_the_neural_linear_bandit(world):
    emb = history_embeddings(world.hist_items, world.n_items, dim=6, seed=0)
    assert emb.shape == (world.n_items, 6)
    norms = np.linalg.norm(emb, axis=1)
    assert np.allclose(norms[norms > 0], 1.0, atol=1e-5)
    seen = np.zeros(world.n_items, dtype=bool)
    seen[world.hist_items[world.hist_items >= 0]] = True
    assert (norms[~seen] == 0).all()  # an item no history contains has no embedding
    feats = EmbeddingFeatures(emb)
    obs = {"candidates": np.array([[1, 2, 3], [4, 5, 6]]), "history": np.array([[-1, 7, 8], [-1, -1, -1]])}
    x = feats(obs)
    assert x.shape == (2, 3, feats.dim) and feats.dim == 8 and np.isfinite(x).all()
    assert (x[:, :, 0] == 1).all() and np.allclose(x[:, :, -1], x[:, :, 1:-1].sum(axis=2))
    assert (x[1, :, 1:] == 0).all()  # a visitor without history has no user vector


# --------------------------------------------------------------------------------------
# B5: bundle discount
# --------------------------------------------------------------------------------------


def test_bundle_demand_has_an_interior_optimum_and_the_bandit_finds_it():
    demand = BundleDemand()
    rng = np.random.default_rng(0)
    sens = rng.lognormal(0.0, 0.5, 100_000)
    levels = np.asarray(DEFAULT_LEVELS)
    share = demand.expected_revenue_share(levels, sens)
    best = int(share.argmax())
    assert 0 < best < len(levels) - 1  # neither "no discount" nor the deepest one
    assert (np.diff(demand.accept_prob(levels, 1.0)) > 0).all()  # deeper discounts sell more
    bandit = DiscountBandit()
    fixed = FixedDiscount(0)
    assert fixed.name == "fixed 0%" and (fixed.select(rng, 5) == 0).all()
    for _ in range(300):
        s = rng.lognormal(0.0, 0.5, 50)
        chosen = bandit.select(rng, 50)
        bandit.update(chosen, rng.random(50) < demand.accept_prob(levels[chosen], s))
    played = bandit.offers / bandit.offers.sum()
    near = [i for i in range(len(levels)) if share[i] > 0.97 * share.max()]
    assert played[near].sum() > 0.6
    assert played @ share > 0.95 * share.max()


# --------------------------------------------------------------------------------------
# regret experiments in the simulator (small sizes; SIMULATED DATA)
# --------------------------------------------------------------------------------------


def _check_curves(out: dict, rounds: int, batch: int, n_seeds: int) -> None:
    assert out["simulated"] is True and out["n_seeds"] == n_seeds and out["requests"] == rounds * batch
    assert out["t"][-1] == rounds * batch and out["t"] == sorted(out["t"])
    for name, curve in out["curves"].items():
        assert len(curve["mean"]) == len(out["t"]) == len(curve["lo"]) == len(curve["hi"])
        assert all(lo <= m <= hi for lo, m, hi in zip(curve["lo"], curve["mean"], curve["hi"], strict=True))
        assert np.all(np.diff(curve["mean"]) >= -1e-9), name  # cumulative regret never falls
        final = out["final"][name]
        assert final["regret"] == pytest.approx(curve["mean"][-1])
        assert final["regret_lo"] <= final["regret"] <= final["regret_hi"]
    json.dumps(out)


def test_b1_regret_curves(world):
    out = ex.arm_regret(world, n_arms=8, rounds=60, batch=50, n_seeds=3, seed=0)
    _check_curves(out, 60, 50, 3)
    final = out["final"]
    assert out["best_arm_ctr"] > out["mean_arm_ctr"] > out["worst_arm_ctr"] > 0
    assert final["uniform"]["regret"] == pytest.approx(
        3000 * (out["best_arm_ctr"] - out["mean_arm_ctr"]), rel=0.15
    )
    assert final["bernoulli_ts"]["regret"] < 0.8 * final["uniform"]["regret"]
    assert final["bernoulli_ts"]["per_request_last_half"] < final["bernoulli_ts"]["per_request"]
    again = ex.arm_regret(world, n_arms=8, rounds=60, batch=50, n_seeds=3, seed=0)
    assert again["final"] == final  # seeded


def test_b2_b3_regret_curves(world):
    out = ex.contextual_regret(world, rounds=40, batch=100, n_candidates=10, n_seeds=2, seed=0)
    _check_curves(out, 40, 100, 2)
    final = out["final"]
    assert set(final) == {
        "random",
        "most popular",
        "linear greedy (B2 baseline)",
        "LinUCB (B2)",
        "linear Thompson (B2)",
        "neural-linear Thompson (B3)",
    }
    for name in ("LinUCB (B2)", "linear Thompson (B2)", "neural-linear Thompson (B3)"):
        assert final[name]["regret"] < 0.9 * final["random"]["regret"], name
        assert final[name]["click_rate"] > final["random"]["click_rate"]
    assert out["oracle_click_rate"] > max(f["click_rate"] for f in final.values())


def test_b4_policy_selection_regret(world):
    out = ex.policy_selection_regret(
        world, rounds=60, batch=100, k=3, n_candidates=10, n_seeds=2, value_n=20_000
    )
    _check_curves(out, 60, 100, 2)
    values = out["arm_values"][0]
    assert out["arms"] == ["uniform", "popular", "category"] and max(values, key=values.get) == "category"
    final = out["final"]
    assert final["Thompson sampling"]["regret"] < 0.6 * final["uniform split"]["regret"]
    assert final["Exp3"]["regret"] < final["uniform split"]["regret"]
    assert final["Thompson sampling"]["share_best_arm_last_tenth"] > 0.7
    assert final["uniform split"]["share_best_arm_last_tenth"] == pytest.approx(1 / 3, abs=0.08)
    assert out["shift"] is None and out["shift_at"] is None


def test_b4_regime_shift_is_reported_per_regime(world):
    shift = {"cat_scale": -4.0, "pref_scale": 0.0}
    out = ex.policy_selection_regret(
        world, rounds=20, batch=50, k=3, n_candidates=10, n_seeds=2, shift=shift, value_n=20_000
    )
    assert out["shift"] == shift and out["shift_at"] == 500 and len(out["arm_values"]) == 2
    before, after = out["arm_values"]
    assert max(before, key=before.get) == "category" and max(after, key=after.get) != "category"


def test_b5_bundle_regret(world):
    out = ex.bundle_regret(world, rounds=80, batch=50, n_seeds=3, seed=0)
    _check_curves(out, 80, 50, 3)
    final = out["final"]
    fixed = {name: f for name, f in final.items() if name.startswith("fixed")}
    assert len(fixed) == len(DEFAULT_LEVELS) and 0 < out["best_level"] < max(DEFAULT_LEVELS)
    best_fixed = f"fixed {100 * out['best_level']:g}%"
    assert fixed[best_fixed]["regret"] == pytest.approx(0.0, abs=1e-9)
    assert final["thompson"]["regret"] < float(np.mean([f["regret"] for f in fixed.values()]))
    assert final["thompson"]["revenue_per_impression"] > fixed["fixed 0%"]["revenue_per_impression"]
    assert (
        final["thompson"]["revenue_lo"]
        <= final["thompson"]["revenue_per_impression"]
        <= final["thompson"]["revenue_hi"]
    )
