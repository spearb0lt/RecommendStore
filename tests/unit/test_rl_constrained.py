"""Constrained policy learning: the game against the exact optimum of a small constrained MDP, then
the oracles and the study on SIMULATED sessions. NumPy and SciPy only: these tests run without torch.

The tabular problem has a known answer: a finite-horizon constrained MDP is a linear programme over
occupancy measures (Altman, Constrained Markov Decision Processes, 1999), solved here with SciPy.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.optimize import linprog

from reco.explore.sampler import ExploreConfig
from reco.rl import constrained as crl
from reco.rl import offline as off
from reco.rl.constrained import Constraint, GameConfig, solve_game
from reco.rl.sessions import (
    CONTEXT_FEATURES,
    HEAD_SHARE,
    SIGNALS,
    LoggingPoolPolicy,
    rollout,
    tail_items,
)
from reco.sim.policies import SlatePolicy, category_scorer
from reco.sim.variants import make_env
from reco.sim.world import World


class TabularCMDP:
    """H steps, S states, A actions, a reward r and m signals g, all in [0, 1] per step."""

    def __init__(self, seed: int, horizon: int = 4, n_states: int = 5, n_actions: int = 3, m: int = 2):
        rng = np.random.default_rng(seed)
        self.h, self.s, self.a, self.m = horizon, n_states, n_actions, m
        self.p = rng.dirichlet(np.ones(n_states), size=(horizon, n_states, n_actions))
        self.r = rng.uniform(0.0, 1.0, size=(horizon, n_states, n_actions))
        self.g = rng.uniform(0.0, 1.0, size=(m, horizon, n_states, n_actions))
        self.mu = np.full(n_states, 1.0 / n_states)

    def best_response(self, lam: np.ndarray) -> np.ndarray:
        """The deterministic policy [H, S] that is optimal for r + lam . g (backward induction)."""
        reward = self.r + np.tensordot(lam, self.g, axes=1)
        v = np.zeros(self.s)
        pi = np.zeros((self.h, self.s), dtype=np.int64)
        for step in range(self.h - 1, -1, -1):
            q = reward[step] + self.p[step] @ v
            pi[step], v = q.argmax(axis=1), q.max(axis=1)
        return pi

    def evaluate(self, pi: np.ndarray) -> tuple[float, np.ndarray]:
        d = np.zeros((self.h, self.s, self.a))
        at = self.mu.copy()
        for step in range(self.h):
            d[step, np.arange(self.s), pi[step]] = at
            at = np.einsum("sa,sat->t", d[step], self.p[step])
        return float((d * self.r).sum()), (d[None] * self.g).sum(axis=(1, 2, 3))

    def optimum(self, tau: np.ndarray) -> float:
        """max sum d r  subject to  sum d g_i >= tau_i  over occupancy measures d[h, s, a]."""
        n = self.h * self.s * self.a
        d = np.arange(n).reshape(self.h, self.s, self.a)
        a_eq, b_eq = [], []
        for s in range(self.s):
            row = np.zeros(n)
            row[d[0, s]] = 1.0
            a_eq.append(row)
            b_eq.append(self.mu[s])
        for step in range(self.h - 1):
            for nxt in range(self.s):
                row = np.zeros(n)
                row[d[step + 1, nxt]] = 1.0
                row[d[step].ravel()] -= self.p[step, :, :, nxt].ravel()
                a_eq.append(row)
                b_eq.append(0.0)
        res = linprog(
            -self.r.ravel(),
            A_ub=-self.g.reshape(self.m, -1),
            b_ub=-np.asarray(tau),
            A_eq=np.array(a_eq),
            b_eq=np.array(b_eq),
            bounds=(0, None),
        )
        assert res.success
        return float(-res.fun)

    def binding_floors(self, share: float = 0.6) -> np.ndarray:
        """Floors between what the unconstrained optimum gives and the most each signal can reach."""
        free = self.evaluate(self.best_response(np.zeros(self.m)))[1]
        top = np.array(
            [self.evaluate(self.best_response(np.eye(self.m)[i] * 1e3))[1][i] for i in range(self.m)]
        )
        return free + share * (top - free)


@pytest.mark.parametrize("seed", [1, 3])
def test_the_game_reaches_the_optimum_of_a_constrained_mdp(seed):
    mdp = TabularCMDP(seed)
    tau = mdp.binding_floors()
    best = mdp.optimum(tau)
    free = mdp.evaluate(mdp.best_response(np.zeros(2)))
    assert (free[1] < tau).all() and free[0] > best + 0.2  # the floors bind and cost something
    cfg = GameConfig(bound=5.0, eta=0.2, omega=0.02, rounds=2000, check_every=100)
    res = solve_game(mdp.best_response, mdp.evaluate, tau, cfg)
    assert res.converged and res.checks[-1]["gap"] <= 0.02
    slack = res.mixture_constraints - tau
    assert (slack > -1e-9).all()  # the mixture meets both floors
    assert best - 0.02 <= res.mixture_objective <= best + 1e-9  # and is within omega of the optimum
    for check in res.checks:  # weak duality: the dual value never falls below the optimum
        assert check["upper"] >= best - 1e-9 and check["upper"] >= check["lower"] - 1e-9
    # no single deterministic iterate does this: each one either breaks a floor or earns less
    values = [mdp.evaluate(p) for p in res.policies]
    assert all((g < tau - 1e-9).any() or j < res.mixture_objective for j, g in values)
    pick = res.best_feasible()
    if pick is not None:
        assert (res.constraints[pick] >= tau).all() and res.objective[pick] <= best + 1e-9


def test_a_bound_below_the_true_multipliers_leaves_a_violation_of_the_size_the_theory_states():
    mdp = TabularCMDP(0)
    tau = mdp.binding_floors()
    best = mdp.optimum(tau)
    small = solve_game(
        mdp.best_response, mdp.evaluate, tau, GameConfig(bound=5.0, eta=0.2, rounds=1000, check_every=1000)
    )
    gap = small.checks[-1]["gap"]
    violation = float(-(small.mixture_constraints - tau).min())
    assert 0.01 < violation <= (small.mixture_objective - best + gap) / 5.0 + 1e-9
    large = solve_game(
        mdp.best_response, mdp.evaluate, tau, GameConfig(bound=10.0, eta=0.2, rounds=1000, check_every=1000)
    )
    assert -(large.mixture_constraints - tau).min() < violation / 4


def test_the_gap_obeys_theorem_4_1_with_the_step_size_it_prescribes():
    mdp = TabularCMDP(1)
    tau = mdp.binding_floors()
    omega, bound, z_max = 0.5, 5.0, 4.0  # every signal is in [0, 1] over four steps
    eta = omega / (4.0 * z_max**2 * bound)
    rounds = int(np.ceil(16.0 * bound**2 * z_max**2 * np.log(3) / omega**2))
    cfg = GameConfig(bound=bound, eta=eta, omega=omega, rounds=rounds, check_every=rounds)
    assert crl.gap_bound(cfg, 2, z_max, rounds) == pytest.approx(
        omega, rel=1e-3
    )  # the theorem's count of rounds
    res = solve_game(mdp.best_response, mdp.evaluate, tau, cfg)
    assert np.abs(np.array(res.constraints) - tau).max() <= z_max
    assert -1e-9 <= res.checks[-1]["gap"] <= omega


def test_the_update_as_printed_in_the_paper_lowers_the_multiplier_of_a_violated_constraint():
    """The reason the implementation departs from line 17 of Algorithm 2: with the printed sign the
    multiplier of a floor that is broken goes to zero, the floor stays broken and the gap stays open."""
    mdp = TabularCMDP(1)
    tau = mdp.binding_floors()
    cfg = GameConfig(bound=5.0, eta=0.2, rounds=1000, check_every=1000, as_printed=True)
    res = solve_game(mdp.best_response, mdp.evaluate, tau, cfg)
    slack = res.mixture_constraints - tau
    broken = int(np.argmin(slack))
    assert slack[broken] < -0.1 and res.lambdas[-1][broken] < 1e-6
    assert res.checks[-1]["gap"] > 1.0 and not res.converged
    right = solve_game(
        mdp.best_response, mdp.evaluate, tau, GameConfig(bound=5.0, eta=0.2, rounds=1000, check_every=1000)
    )
    assert right.checks[-1]["gap"] < 0.05


def test_the_first_multipliers_the_slack_coordinate_and_the_stopping_rule():
    seen: list[np.ndarray] = []

    def best_response(lam):
        seen.append(lam)
        return len(seen)

    # every policy has value 1 and meets the floor with room: nothing to trade
    res = solve_game(
        best_response, lambda p: (1.0, np.array([0.5])), [0.0], GameConfig(bound=3.0, rounds=9, check_every=3)
    )
    assert seen[0] == pytest.approx([1.5])  # B / (m + 1)
    assert all(lam.sum() == pytest.approx(3.0) and (lam >= 0).all() for lam in res.lambdas)
    assert res.lambdas[1][0] < res.lambdas[0][0]  # a floor that holds loses weight to the slack
    # upper = 1 + lambda_bar * 0.5, lower = 1: the gap is what the multiplier still charges
    assert res.checks[0]["gap"] == pytest.approx(res.checks[0]["lambda_bar"][0] * 0.5)
    assert not res.converged and res.rounds == 9 and len(res.checks) == 3
    with pytest.raises(ValueError):
        solve_game(best_response, lambda p: (1.0, np.array([0.5, 0.5])), [0.0])
    with pytest.raises(ValueError):
        solve_game(best_response, lambda p: (1.0, np.array([0.5])), [0.0], GameConfig(eta=0.0))


def test_a_share_floor_is_a_linear_constraint_on_totals():
    c = Constraint("tail", 0.4)
    per_request = {"tail": np.array([1.0, 0.0, 1.0, 0.0, 0.0]), "shown": np.ones(5)}
    assert c.values(per_request) == pytest.approx([0.6, -0.4, 0.6, -0.4, -0.4])
    assert c.threshold == 0.0
    totals = {"tail": np.array([2.0]), "shown": np.array([5.0])}
    assert c.values(totals) == pytest.approx(
        [per_request["tail"].sum() - 0.4 * 5]
    )  # the same line serves both
    # exactly at the floor the slack is zero, and the share comes back from the slack and the length
    assert Constraint("tail", 0.4).values(totals)[0] == pytest.approx(0.0)
    assert crl.estimated_shares(np.array([0.5]), 5.0, (c,)) == pytest.approx([0.5])
    total = Constraint("click", 0.3, share=False)
    assert total.threshold == 0.3 and total.values({"click": np.array([1.0, 0.0])}) == pytest.approx(
        [1.0, 0.0]
    )
    assert crl.estimated_shares(np.array([0.35]), 5.0, (total,)) == pytest.approx([0.35])
    with pytest.raises(ValueError):
        Constraint("nonsense", 0.1)
    with pytest.raises(ValueError):
        Constraint("tail", 1.5)


@pytest.fixture(scope="module")
def sessions():
    """SIMULATED one-slot sessions on a synthetic world."""
    world = World.synthetic(n_items=400, seed=0)
    env = make_env(world, "base", n_users=1000, slate_size=1, n_candidates=10, horizon=8)
    logger = LoggingPoolPolicy(
        SlatePolicy(category_scorer(world.public), ExploreConfig(temperature=3.0, epsilon=0.3), 1)
    )
    return world, env, logger, rollout(env, logger, 4000, seed=1, record=True)


def test_the_rollout_records_what_every_request_produced(sessions):
    _, _, _, result = sessions
    data = result.transitions
    assert set(data.signals) == set(SIGNALS) and all(len(v) == len(data) for v in data.signals.values())
    assert (data.signals["shown"] == 1.0).all()
    assert np.allclose(data.signals["click"], data.reward)  # the engagement reward is the click
    assert (data.signals["new_category"][data.t == 0] == 1.0).all()  # nothing has been shown yet
    assert (data.signals["purchase"] <= data.signals["cart"]).all()
    assert (data.signals["cart"] <= data.signals["click"]).all()
    assert ((data.signals["revenue"] > 0) == (data.signals["purchase"] > 0)).all()
    # per-session totals are the sums of the rows, and the total of `shown` is the session's length
    for name in SIGNALS:
        total = np.zeros(data.n_episodes)
        np.add.at(total, data.episode, data.signals[name])
        assert np.allclose(total, result.totals[name], atol=1e-4)
    assert np.allclose(result.totals["shown"], result.lengths)
    assert np.allclose(result.totals["click"], result.returns)
    # new_category against the session feature it can be read from: how often the category was shown
    shown_before = data.feats[np.arange(len(data)), data.action, -4]
    assert ((shown_before == 0.0) == (data.signals["new_category"] == 1.0)).all()
    assert 0.0 < data.signals["tail"].mean() < 1.0
    assert data.meta["head_share"] == HEAD_SHARE
    means = result.signal_means()
    assert means["click"]["value"] == pytest.approx(result.summary()["return"])
    # the two halves of a split keep their rows' signals, and another reward leaves the rest shared
    first, second = data.split(0.5)
    assert len(first.signals["tail"]) == len(first) and len(second.signals["tail"]) == len(second)
    assert first.signals["tail"].sum() + second.signals["tail"].sum() == pytest.approx(
        data.signals["tail"].sum()
    )
    swapped = data.with_reward(data.signals["tail"])
    assert swapped.feats is data.feats and np.allclose(swapped.reward, data.signals["tail"])
    with pytest.raises(ValueError):
        data.with_reward(np.zeros(3))


def test_context_features_carry_the_signals_and_the_state_of_the_pool(sessions):
    world, env, logger, result = sessions
    plain = result.transitions
    data = rollout(env, logger, 4000, seed=1, record=True, features="context").transitions
    names = list(CONTEXT_FEATURES)
    assert data.feats.shape[2] == len(names) and data.meta["features"] == names
    assert data.meta["feature_set"] == "context" and plain.meta["feature_set"] == "session"
    # the logging policy does not read the features, so it is the same log with more columns
    assert np.array_equal(data.action, plain.action)
    assert np.allclose(data.feats[:, :, : plain.feats.shape[2]], plain.feats)
    rows = np.arange(len(data))
    col = {n: data.feats[:, :, names.index(n)] for n in names}
    assert np.array_equal(col["is_tail"][rows, data.action], data.signals["tail"])
    assert np.array_equal(col["is_new_category"][rows, data.action], data.signals["new_category"])
    assert np.allclose(col["pool_tail_share"], col["is_tail"].mean(axis=1, keepdims=True))
    assert np.allclose(col["pool_new_category_share"], col["is_new_category"].mean(axis=1, keepdims=True))
    both = (col["is_tail"] * col["is_new_category"]).mean(axis=1, keepdims=True)
    assert np.allclose(col["pool_tail_and_new_share"], both)
    m = data.feats.shape[1]
    assert (col["pool_same_category_share"] >= 1.0 / m - 1e-6).all()  # a candidate shares its own category
    assert (col["pool_same_category_tail_share"] <= col["pool_same_category_share"] + 1e-6).all()
    assert (col["pool_same_category_tail_share"] >= col["is_tail"] / m - 1e-6).all()
    assert (col["categories_shown"][data.t == 0] == 0.0).all()  # nothing shown before the first request
    assert (col["categories_shown"][data.t == 1] == np.float32(np.log1p(1.0))).all()
    assert tail_items(world.public).mean() == pytest.approx(1.0 - HEAD_SHARE, abs=1.0 / world.n_items)
    with pytest.raises(KeyError):
        rollout(env, logger, 10, seed=1, features="nonsense")


def test_summaries_shares_and_the_value_of_a_mixture(sessions):
    _, env, logger, result = sessions
    cons = (Constraint("tail", 0.4), Constraint("new_category", 0.65), Constraint("click", 0.2, share=False))
    value = crl.summarise(result, cons)
    tot = result.totals
    assert value["objective"]["value"] == pytest.approx(tot["click"].mean())
    assert value["constraints"][0]["value"] == pytest.approx((tot["tail"] - 0.4 * tot["shown"]).mean())
    assert value["constraints"][2]["slack"] == pytest.approx(tot["click"].mean() - 0.2)
    share = crl.shares(value, cons)
    assert share[0] == pytest.approx(tot["tail"].sum() / tot["shown"].sum())
    assert share[2] == pytest.approx(tot["click"].mean())
    # the sign of the slack is the side of the floor the share is on
    for row, s, c in zip(value["constraints"][:2], share[:2], cons[:2], strict=True):
        assert (row["slack"] >= 0) == (s >= c.floor)
    other = crl.true_values(env, logger, cons, 2000, seed=5)
    both = crl.combine([value, other])
    assert both["objective"]["value"] == pytest.approx(
        (value["objective"]["value"] + other["objective"]["value"]) / 2
    )
    assert both["objective"]["se"] == pytest.approx(
        np.hypot(value["objective"]["se"], other["objective"]["se"]) / 2
    )
    assert both["totals"]["tail"] == pytest.approx((value["totals"]["tail"] + other["totals"]["tail"]) / 2)
    assert both["n"] == 6000


def _truth(shares, floors, se, length=5.0, objective=0.3):
    """A saved true value: slack = (share - floor) * length, as `summarise` computes it."""
    return {
        "objective": {"value": objective, "se": 0.002},
        "slack": [{"value": (s - f) * length, "se": se} for s, f in zip(shares, floors, strict=True)],
        "shares": list(shares),
        "length": length,
        "n": 4000,
    }


def test_a_floor_is_missed_only_beyond_the_error_of_its_measurement():
    cons = (Constraint("tail", 0.4), Constraint("new_category", 0.65))
    floors = [0.4, 0.65]
    # seed 0: on the second floor from below by 0.0004 (well inside 2 standard errors);
    # seed 1: above both; seed 2: 3 points under the first floor
    measured = ([0.41, 0.6496], [0.42, 0.66], [0.37, 0.66])
    cells = [
        {
            "policies": {"logging": {"true": _truth(m, floors, se=0.005)}},
            "arms": {
                "fqe": {
                    "mixture": {
                        "true": _truth(m, floors, se=0.005),
                        "estimate": {
                            "objective": 0.31,
                            "shares": [0.45, 0.66],
                            "floors": floors,
                            "length": 5.0,
                        },
                    }
                }
            },
        }
        for m in measured
    ]
    summary = crl.summarise_study(cells, cons)
    assert set(summary) == {"logging", "fqe:mixture"}
    mix = summary["fqe:mixture"]
    assert mix["n_seeds"] == 3
    assert mix["feasible_strict"] == 1  # only seed 1 measures at or above both floors
    assert mix["feasible"] == 2 and mix["feasible_each"] == [2, 3]  # seed 0 is on the floor within error
    assert mix["shortfall"]["max"] == pytest.approx(0.03) and mix["shortfall"]["mean"] == pytest.approx(
        (0.0004 + 0.0 + 0.03) / 3
    )
    assert mix["called_feasible"] == 3  # the log's own estimates clear the floors it was held to
    assert mix["share_error"] == pytest.approx([0.45 - 0.4, 0.66 - (0.6496 + 0.66 + 0.66) / 3])
    assert "estimated_shares" not in summary["logging"]


class _Fixed:
    """Almost always the candidate at one index of the pool."""

    def __init__(self, index: int) -> None:
        self.index, self.name = index, f"fixed_{index}"

    def probs(self, feats, obs=None):
        p = np.full(feats.shape[:2], 1e-9)
        p[:, self.index] = 1.0
        return p / p.sum(axis=1, keepdims=True)


def test_the_mixture_keeps_one_policy_for_a_whole_session(sessions):
    _, env, _, _ = sessions
    first, last = _Fixed(0), _Fixed(9)
    mixture = crl.SessionMixture([first, last], seed=3)
    played = rollout(env, mixture, 4000, seed=11, record=True)
    data = played.transitions
    per_session = np.zeros((data.n_episodes, 2))
    np.add.at(per_session, (data.episode, (data.action == 9).astype(int)), 1.0)
    assert (per_session.min(axis=1) == 0).all()  # no session saw both policies
    assert 0.45 < (per_session[:, 1] > 0).mean() < 0.55
    # so its value is the mean of the two policies' values
    cons = (Constraint("tail", 0.4),)
    parts = [crl.true_values(env, p, cons, 4000, seed=20 + i) for i, p in enumerate((first, last))]
    expect = crl.combine(parts)
    got = crl.summarise(played, cons)
    se = np.hypot(expect["objective"]["se"], got["objective"]["se"])
    assert got["objective"]["value"] == pytest.approx(expect["objective"]["value"], abs=4 * se)
    assert got["totals"]["shown"] == pytest.approx(expect["totals"]["shown"], rel=0.05)
    with pytest.raises(ValueError):
        mixture.probs(data.feats[:5], None)
    with pytest.raises(ValueError):
        crl.SessionMixture([])


def test_the_offline_oracle_moves_the_policy_toward_the_signal_it_is_paid_for(sessions):
    _, env, _, result = sessions
    cons = (Constraint("tail", 0.5),)
    cfg = off.OfflineConfig(hidden=(32,), steps=600, batch=128, seed=0)
    eval_cfg = off.OfflineConfig(hidden=(32,), steps=3000, lr=2e-3)
    oracle = crl.OfflineOracle(result.transitions, cons, cfg, eval_cfg=eval_cfg)
    assert oracle.thresholds == pytest.approx([0.0])
    free, paid = oracle.best_response(np.zeros(1)), oracle.best_response(np.array([2.0]))
    share = [crl.shares(crl.true_values(env, p, cons, 3000, seed=30), cons)[0] for p in (free, paid)]
    assert share[1] > share[0] + 0.2

    # the evaluation of the logging policy itself returns what the log contains
    class Logged:
        at = 0

        def probs(self, feats, obs=None):  # called on consecutive blocks of the log's rows
            rows = slice(self.at, self.at + len(feats))
            self.at = (self.at + len(feats)) % len(result.transitions)
            return result.transitions.pi_log[rows].astype(np.float64)

    j, g, details = oracle.evaluate(Logged())
    tot = result.totals
    assert j == pytest.approx(tot["click"].mean(), abs=0.03)
    assert details["length"] == pytest.approx(tot["shown"].mean(), rel=0.05)
    assert crl.estimated_shares(g, details["length"], cons)[0] == pytest.approx(
        tot["tail"].sum() / tot["shown"].sum(), abs=0.03
    )
    assert oracle.fits == 3
    stripped = result.transitions.with_reward(result.transitions.reward)
    stripped.signals = {}
    with pytest.raises(ValueError):
        crl.OfflineOracle(stripped, cons, cfg)


@pytest.mark.slow
def test_the_study_runs_saves_resumes_and_builds_its_lab_section(tmp_path):
    """End to end at toy sizes: the numbers mean nothing, the structure must hold."""
    world = World.synthetic(n_items=400, seed=0)
    kw = dict(
        n_episodes=1500, n_truth=1000, n_baseline=1000, n_game=500, m=10, horizon=6, steps=150, batch=64
    )
    game = GameConfig(bound=0.5, eta=0.3, rounds=3, check_every=2)
    cons = (Constraint("tail", 0.3), Constraint("new_category", 0.6))
    result = crl.study(world, seeds=(0,), constraints=cons, game=game, out_dir=tmp_path, **kw)
    assert result["simulated"] and result["seeds"] == [0] and result["n_items"] == 400
    cell = result["cells"][0]
    assert set(cell["arms"]) == {"fqe", "corrected", "simulator"} and cell["features"] == "context"
    # the corrected arm plays with floors raised by what the log overstated for the first mixture
    first = cell["arms"]["fqe"]["mixture"]
    over = np.maximum(np.array(first["estimate"]["shares"]) - np.array(first["true"]["shares"]), 0.0)
    assert cell["arms"]["corrected"]["floors"] == pytest.approx(np.minimum(np.array([0.3, 0.6]) + over, 0.99))
    assert cell["arms"]["fqe"]["floors"] == [0.3, 0.6] == cell["arms"]["simulator"]["floors"]
    for arm in cell["arms"].values():
        assert len(arm["rounds"]) == 3 and [c["round"] for c in arm["checks"]] == [2, 3]
        assert len(arm["rounds"][0]["lambda"]) == 2 and arm["rounds"][0]["lambda"] == pytest.approx(
            [0.5 / 3] * 2
        )
        truths = [r["true"]["objective"]["value"] for r in arm["rounds"]]
        assert arm["mixture"]["true"]["objective"]["value"] == pytest.approx(np.mean(truths))
        assert arm["rounds"][-1]["mixture_true"]["shares"] == pytest.approx(arm["mixture"]["true"]["shares"])
        assert min(arm["mixture"]["true"]["shares"]) >= 0.0 and max(arm["mixture"]["true"]["shares"]) <= 1.0
        assert len(arm["mixture"]["estimate"]["shares"]) == 2
    assert {"logging", "unconstrained", "fqe:mixture", "simulator:mixture"} <= set(result["summary"])
    assert result["summary"]["fqe:mixture"]["n_seeds"] == 1
    saved = json.loads((tmp_path / "constrained.json").read_text(encoding="utf-8"))
    assert saved["cells"][0]["arms"]["fqe"]["mixture"]["true"]["shares"] == pytest.approx(
        cell["arms"]["fqe"]["mixture"]["true"]["shares"]
    )
    # a second seed is added to the saved one, and a change of settings starts again
    more = crl.study(world, seeds=(0, 1), constraints=cons, game=game, out_dir=tmp_path, resume=True, **kw)
    assert more["seeds"] == [0, 1] and more["cells"][0] == saved["cells"][0]
    assert more["summary"]["fqe:mixture"]["n_seeds"] == 2
    again = crl.study(
        world,
        seeds=(0,),
        constraints=(Constraint("tail", 0.2),),
        game=game,
        out_dir=tmp_path,
        resume=True,
        save=False,
        **kw,
    )
    assert len(again["cells"][0]["arms"]["fqe"]["rounds"][0]["lambda"]) == 1

    check = crl.evaluation_check(
        world,
        constraints=cons,
        multipliers=((0.0, 0.0), (0.2, 0.2)),
        by_step=1,
        n_episodes=1500,
        n_truth=1500,
        m=10,
        horizon=6,
        steps=150,
        batch=64,
        out_dir=tmp_path,
    )
    assert check["simulated"] and set(check["feature_sets"]) == {"session", "context"}
    assert crl.load_check(tmp_path)["seed"] == 0
    for fs, block in check["feature_sets"].items():
        assert [r["policy"] for r in block["rows"]] == ["logging", "best response", "best response"]
        assert (block["by_step"] is not None) == (fs == "context")
        assert block["rows"][0]["multipliers"] is None and len(block["rows"][0]["estimate"]["shares"]) == 2
    steps = check["feature_sets"]["context"]["by_step"]
    assert steps[0]["step"] == 1 and steps[0]["new_category"]["true"] == 1.0
    assert steps[0]["new_category"]["on_logged_states"] == pytest.approx(1.0)
    assert all(0.0 <= r["tail"][k] <= 1.0 for r in steps for k in ("true", "on_logged_states", "logging"))

    # the summary is derived: a saved file without one (or with an older one) loads with the current one
    on_disk = json.loads((tmp_path / "constrained.json").read_text(encoding="utf-8"))
    on_disk["summary"] = {"stale": True}
    (tmp_path / "constrained.json").write_text(json.dumps(on_disk), encoding="utf-8")
    loaded = crl.load(tmp_path)
    assert loaded["summary"].keys() == more["summary"].keys()
    assert loaded["summary"]["fqe:mixture"]["shortfall"] == more["summary"]["fqe:mixture"]["shortfall"]
    assert (
        0
        <= loaded["summary"]["fqe:mixture"]["feasible_strict"]
        <= loaded["summary"]["fqe:mixture"]["feasible"]
    )

    assert len(crl.lab_section(more)["blocks"]) < len(crl.lab_section(more, check)["blocks"])
    section = crl.lab_section(more, check)
    assert section["id"] == crl.SECTION_ID and "SIMULATED" in section["text"].upper()
    kinds = [b["type"] for b in section["blocks"]]
    assert "table" in kinds and "line" in kinds and "note" in kinds
    table = next(b for b in section["blocks"] if b["type"] == "table")
    keys = {c["key"] for c in table["columns"]}
    assert table["rows"] and keys <= set().union(*table["rows"])
    json.dumps(section, allow_nan=False)
