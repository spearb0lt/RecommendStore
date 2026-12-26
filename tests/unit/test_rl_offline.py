"""R3: offline RL and the session estimators against a small MDP whose answers are known exactly.

The MDP has three stages of two states each and three actions; an episode walks through the stages
and ends. Q^pi and Q* follow from backward induction. NumPy only: these tests run without torch.
"""

from __future__ import annotations

import numpy as np
import pytest

from reco.explore.sampler import ExploreConfig
from reco.rl import offline as off
from reco.rl import seq_ope
from reco.rl.qmodels import MLP, ClonedPolicy, QPolicy, UniformPolicy, bcq_allowed, softmax
from reco.rl.sessions import SESSION_FEATURES, LoggingPoolPolicy, Transitions, rollout
from reco.sim.policies import SlatePolicy, category_scorer
from reco.sim.variants import make_env
from reco.sim.world import World

STAGES, PER_STAGE, N_ACT = 3, 2, 3
N_STATE = STAGES * PER_STAGE
LINEAR = off.OfflineConfig(hidden=(), lr=0.03, steps=3000, batch=512, target_every=300)


class TinyMDP:
    def __init__(self, seed: int = 0, deterministic: bool = False) -> None:
        rng = np.random.default_rng(seed)
        self.reward = rng.uniform(0.0, 1.0, size=(N_STATE, N_ACT))
        # P[s, a] = probability of landing on the first state of the next stage
        self.p_first = rng.uniform(0.1, 0.9, size=(N_STATE, N_ACT))
        self.deterministic = deterministic
        if deterministic:
            self.p_first = (self.p_first > 0.5).astype(np.float64)

    def q_of(self, pi: np.ndarray | None) -> np.ndarray:
        """Q^pi by backward induction; Q* when `pi` is None."""
        q = np.zeros((N_STATE, N_ACT))
        v_next = np.zeros(PER_STAGE)
        for stage in range(STAGES - 1, -1, -1):
            for j in range(PER_STAGE):
                s = stage * PER_STAGE + j
                q[s] = self.reward[s] + self.p_first[s] * v_next[0] + (1 - self.p_first[s]) * v_next[1]
            block = q[stage * PER_STAGE : (stage + 1) * PER_STAGE]
            v_next = (
                block.max(axis=1)
                if pi is None
                else (pi[stage * PER_STAGE : (stage + 1) * PER_STAGE] * block).sum(axis=1)
            )
        return q

    def start_value(self, pi: np.ndarray | None) -> float:
        q = self.q_of(pi)
        v = q[:PER_STAGE].max(axis=1) if pi is None else (pi[:PER_STAGE] * q[:PER_STAGE]).sum(axis=1)
        return float(v.mean())  # the start state is uniform over the first stage

    def log(
        self, n: int, behaviour: np.ndarray, seed: int = 0, noisy_reward: bool = True
    ) -> tuple[Transitions, np.ndarray]:
        """n episodes under `behaviour` [S, A]. Returns the transitions and the state of every row."""
        rng = np.random.default_rng(seed)
        eye = np.eye(N_STATE * N_ACT, dtype=np.float32).reshape(N_STATE, N_ACT, N_STATE * N_ACT)
        state = rng.integers(0, PER_STAGE, n)
        states, actions, rewards = [], [], []
        for stage in range(STAGES):
            s = stage * PER_STAGE + state if stage else state
            a = (rng.random(n)[:, None] > np.cumsum(behaviour[s], axis=1)).sum(axis=1).clip(max=N_ACT - 1)
            mean = self.reward[s, a]
            r = (rng.random(n) < mean).astype(np.float64) if noisy_reward and not self.deterministic else mean
            states.append(s)
            actions.append(a)
            rewards.append(r)
            state = np.where(rng.random(n) < self.p_first[s, a], 0, 1)
        s_all, a_all = np.concatenate(states), np.concatenate(actions)
        rows = np.arange(STAGES * n)
        stage_of = rows // n
        data = Transitions(
            feats=eye[s_all],
            action=a_all,
            reward=np.concatenate(rewards),
            done=stage_of == STAGES - 1,
            next_index=np.where(stage_of < STAGES - 1, rows + n, -1),
            propensity=behaviour[s_all, a_all],
            pi_log=behaviour[s_all].astype(np.float32),
            episode=rows % n,
            t=stage_of,
            n_episodes=n,
        )
        return data, s_all


def _table(net: MLP) -> np.ndarray:
    eye = np.eye(N_STATE * N_ACT, dtype=np.float32).reshape(N_STATE, N_ACT, N_STATE * N_ACT)
    return net(eye)


def _policy(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).dirichlet(np.full(N_ACT, 1.5), size=N_STATE)


def test_mlp_backward_matches_numeric_gradient():
    rng = np.random.default_rng(0)
    net = MLP(5, (7, 6), seed=1)
    x, target = rng.normal(size=(4, 3, 5)), rng.normal(size=(4, 3))

    def loss() -> float:
        return float(0.5 * ((net(x) - target) ** 2).sum())

    out, acts = net.forward(x, cache=True)
    grads = net.backward(acts, out - target)
    for param, grad in zip(net.params(), grads, strict=True):
        flat = param.reshape(-1)
        for j in rng.choice(flat.size, size=min(flat.size, 6), replace=False):
            keep = flat[j]
            flat[j] = keep + 1e-6
            up = loss()
            flat[j] = keep - 1e-6
            down = loss()
            flat[j] = keep
            assert grad.reshape(-1)[j] == pytest.approx((up - down) / 2e-6, abs=1e-5)


def test_mlp_round_trips_through_a_file(tmp_path):
    net = MLP(4, (8,), seed=3).fit_scaler(np.random.default_rng(0).normal(size=(50, 2, 4)))
    x = np.random.default_rng(1).normal(size=(6, 2, 4))
    again = MLP.load(net.save(tmp_path / "q.npz"))
    assert np.allclose(net(x), again(x))


def test_fitted_q_evaluation_recovers_the_known_value():
    mdp = TinyMDP(seed=0)
    behaviour, target = _policy(1), _policy(2)
    data, states = mdp.log(30_000, behaviour, seed=3)
    q, _ = off.fqe(data, target[states], LINEAR)
    exact = mdp.q_of(target)
    assert np.abs(_table(q) - exact).max() < 0.08  # Q-values run from 0 to about 2
    estimate = seq_ope.direct(q(data.feats), data, target[states])
    assert estimate.value == pytest.approx(mdp.start_value(target), abs=0.03)
    # the value of the target differs from the value of the behaviour policy, so this is not a tautology
    assert abs(mdp.start_value(target) - mdp.start_value(behaviour)) > 0.03


def test_vector_fqe_recovers_every_signal_at_once():
    """One network with an output per signal, each with its own Bellman target, against the exact
    Q^pi of both signals. The second signal is five times larger, which the per-signal scaling absorbs."""
    mdp = TinyMDP(seed=0)
    behaviour, target = _policy(1), _policy(2)
    data, states = mdp.log(30_000, behaviour, seed=3)
    other = TinyMDP(seed=0)  # the same dynamics with another reward table
    other.reward = 5.0 * np.random.default_rng(9).uniform(size=(N_STATE, N_ACT))
    second = other.reward[states, data.action]
    net, scale, info = off.fqe_vector(data, np.column_stack([data.reward, second]), target[states], LINEAR)
    assert info["signals"] == 2 and scale.shape == (2,) and scale[1] > 2 * scale[0]
    table = _table(net) * scale
    assert table.shape == (N_STATE, N_ACT, 2)
    assert np.abs(table[..., 0] - mdp.q_of(target)).max() < 0.08
    assert np.abs(table[..., 1] - other.q_of(target)).max() < 0.4
    value, se = off.start_values(net, scale, data, target[states])
    assert value[0] == pytest.approx(mdp.start_value(target), abs=0.03)
    assert value[1] == pytest.approx(other.start_value(target), abs=0.15)
    assert (se > 0).all() and abs(other.start_value(target) - other.start_value(behaviour)) > 0.05
    with pytest.raises(ValueError):
        off.fqe_vector(data, data.reward, target[states], LINEAR)


def test_a_network_with_several_outputs_has_the_right_gradient():
    rng = np.random.default_rng(0)
    net = MLP(4, (5,), seed=1, n_out=3)
    net.w[-1] = rng.normal(size=net.w[-1].shape)
    x = rng.normal(size=(6, 2, 4))
    weight = rng.normal(size=(6, 2, 3))
    out, acts = net.forward(x, cache=True)
    assert out.shape == (6, 2, 3)
    grads = net.backward(acts, weight)
    for p, g in zip(net.params(), grads, strict=True):
        i = np.unravel_index(int(np.argmax(np.abs(g))), g.shape)
        keep = p[i]
        p[i] = keep + 1e-6
        up = float((net(x) * weight).sum())
        p[i] = keep - 1e-6
        down = float((net(x) * weight).sum())
        p[i] = keep
        assert (up - down) / 2e-6 == pytest.approx(g[i], rel=1e-5)
    assert MLP(4, (5,), seed=1)(x).shape == (6, 2)  # one output: the shape it always had


def test_double_dqn_recovers_the_optimal_q_function_from_uniform_logs():
    mdp = TinyMDP(seed=0)
    data, _ = mdp.log(30_000, np.full((N_STATE, N_ACT), 1.0 / N_ACT), seed=4)
    q, info = off.fit_q(data, LINEAR)
    assert np.abs(_table(q) - mdp.q_of(None)).max() < 0.12  # Q-values run from 0 to about 3
    greedy = np.eye(N_ACT)[np.argmax(_table(q), axis=1)]
    assert mdp.start_value(greedy) > mdp.start_value(None) - 0.03  # the greedy policy is near-optimal
    assert info["alpha"] == 0.0


def test_behaviour_cloning_recovers_the_logging_policy():
    mdp = TinyMDP(seed=0)
    behaviour = _policy(5)
    data, _ = mdp.log(30_000, behaviour, seed=6)
    net, info = off.fit_bc(data, LINEAR)
    assert np.abs(softmax(_table(net)) - behaviour).max() < 0.03
    entropy = float(-(behaviour * np.log(behaviour)).sum(axis=1).mean())
    assert info["cross_entropy"] == pytest.approx(entropy, abs=0.05)
    cloned = ClonedPolicy(net, epsilon=0.0)
    assert np.abs(cloned.probs(data.feats[:100]) - data.pi_log[:100]).max() < 0.03


def test_cql_lowers_q_on_actions_the_log_never_took():
    """Action 2 is never logged. Double DQN leaves its Q-value wherever the function approximator
    puts it; CQL pushes it below every logged action, more so with a larger alpha."""
    mdp = TinyMDP(seed=0)
    behaviour = np.tile(np.array([0.5, 0.5, 0.0]), (N_STATE, 1))
    data, _ = mdp.log(20_000, behaviour, seed=7)
    cfg = off.OfflineConfig(hidden=(32,), lr=3e-3, steps=2500, target_every=250)
    gaps, logged = {}, {}
    for alpha in (0.0, 1.0, 4.0):
        net, info = off.fit_q(data, cfg, alpha=alpha)
        table = _table(net)
        gaps[alpha] = float((table[:, 2] - table[:, :2].min(axis=1)).mean())
        logged[alpha] = float(table[:, :2].mean())
        if alpha > 0:
            assert (table[:, 2] < table[:, :2].min(axis=1)).all()
            assert QPolicy(net).probs(data.feats[:200]).argmax(axis=1).max() < 2
            assert info["cql_gap"] is not None
    assert gaps[1.0] < gaps[0.0] - 1.0
    assert gaps[4.0] < gaps[0.0] - 1.0
    # and it is conservative on the logged actions too: their values fall as alpha grows
    assert logged[4.0] < logged[1.0] < logged[0.0]


def test_bcq_threshold_rule():
    g = np.array([[0.6, 0.3, 0.1], [0.34, 0.33, 0.33], [0.9, 0.05, 0.05]])
    assert bcq_allowed(g, 0.3).tolist() == [[True, True, False], [True, True, True], [True, False, False]]
    assert bcq_allowed(g, 0.0).all()  # no constraint
    assert bcq_allowed(g, 1.0).sum(axis=1).tolist() == [1, 1, 1]  # only the most likely action: cloning


def test_bcq_never_takes_a_rarely_logged_action_and_dqn_does():
    """Action 2 pays best everywhere and is logged 4% of the time. Unconstrained Q-learning finds it;
    BCQ at the paper's threshold of 0.3 is not allowed to, and settles for the best common action."""
    mdp = TinyMDP(seed=0)
    mdp.reward[:, :2] *= 0.6
    mdp.reward[:, 2] = 0.95
    behaviour = np.tile(np.array([0.48, 0.48, 0.04]), (N_STATE, 1))
    data, _ = mdp.log(40_000, behaviour, seed=8)
    bc, _ = off.fit_bc(data, LINEAR)
    dqn, _ = off.fit_q(data, LINEAR)
    bcq, info = off.fit_q(data, LINEAR, behaviour=bc, threshold=0.3)
    assert info["threshold"] == 0.3
    eye = np.eye(N_STATE * N_ACT, dtype=np.float32).reshape(N_STATE, N_ACT, N_STATE * N_ACT)
    assert (QPolicy(dqn).probs(eye).argmax(axis=1) == 2).all()
    picks = QPolicy(bcq, behaviour=bc, threshold=0.3).probs(eye).argmax(axis=1)
    assert (picks != 2).all()
    # among the allowed actions BCQ is greedy on the constrained optimum
    constrained = mdp.q_of(np.tile(np.array([0.5, 0.5, 0.0]), (N_STATE, 1)))  # any policy without action 2
    assert (picks[-PER_STAGE:] == np.argmax(constrained[-PER_STAGE:, :2], axis=1)).all()


def test_per_decision_importance_sampling_is_unbiased_and_loses_sample_size():
    mdp = TinyMDP(seed=0)
    behaviour, target = _policy(1), _policy(9)
    truth = mdp.start_value(target)
    values, ess = [], []
    for rep in range(40):
        data, states = mdp.log(3000, behaviour, seed=100 + rep)
        e = seq_ope.pdis(data, target[states])
        values.append(e.value)
        ess.append(e.diagnostics["ess_share"])
        assert e.diagnostics["ess_step_0"] >= e.diagnostics["ess_step_2"]
    se = np.std(values, ddof=1) / np.sqrt(len(values))
    assert abs(np.mean(values) - truth) < 4 * se
    assert np.mean(ess) < 0.8
    # the plain trajectory estimator and the weighted one agree with it in expectation
    data, states = mdp.log(60_000, behaviour, seed=7)
    assert seq_ope.is_trajectory(data, target[states]).value == pytest.approx(truth, abs=0.05)
    assert seq_ope.wpdis(data, target[states]).value == pytest.approx(truth, abs=0.03)
    # evaluating the logging policy itself: all weights are one
    own = seq_ope.pdis(data, behaviour[states])
    assert own.value == pytest.approx(seq_ope.logged_return(data).value)
    assert own.ess == pytest.approx(data.n_episodes)


def test_sequential_dr_is_exact_with_the_true_q_in_a_deterministic_mdp():
    """Known answer: with deterministic rewards and transitions and Q_hat = Q^pi, every correction
    term of Jiang and Li's recursion is zero, so the estimate equals the true value on any log."""
    mdp = TinyMDP(seed=2, deterministic=True)
    behaviour, target = _policy(1), _policy(9)
    data, states = mdp.log(400, behaviour, seed=11)
    exact_q = mdp.q_of(target)[states]
    start = data.start
    expected = float((target[states[start]] * exact_q[start]).sum(axis=1).mean())
    estimate = seq_ope.sequential_dr(data, target[states], exact_q)
    assert estimate.value == pytest.approx(expected, abs=1e-9)
    # and with a wrong Q it is still unbiased on a stochastic MDP
    noisy = TinyMDP(seed=0)
    truth = noisy.start_value(target)
    wrong = np.random.default_rng(0).uniform(0, 2, size=(N_STATE, N_ACT))
    values = []
    for rep in range(40):
        data, states = noisy.log(3000, behaviour, seed=300 + rep)
        values.append(seq_ope.sequential_dr(data, target[states], wrong[states]).value)
    assert abs(np.mean(values) - truth) < 4 * np.std(values, ddof=1) / np.sqrt(len(values))


def test_rollout_log_is_consistent_and_on_policy_estimates_recover_the_logged_return():
    """SIMULATED sessions with the quit mechanism. The log's pointers and propensities are checked,
    then two known answers: importance sampling of the logging policy itself returns the logged
    return exactly, and fitted Q evaluation of the logging policy returns it approximately."""
    world = World.synthetic(n_items=400, seed=0)
    env = make_env(world, "base", n_users=1500, slate_size=1, n_candidates=10, horizon=8)
    logger = LoggingPoolPolicy(
        SlatePolicy(category_scorer(world.public), ExploreConfig(temperature=3.0, epsilon=0.3), 1)
    )
    result = rollout(env, logger, 6000, seed=1, record=True)
    data = result.transitions
    assert data is not None and data.simulated
    assert data.feats.shape[1:] == (10, len(SESSION_FEATURES))
    assert data.n_episodes == 6000 and len(np.unique(data.episode)) == 6000
    linked = data.next_index >= 0
    assert (data.episode[data.next_index[linked]] == data.episode[linked]).all()
    assert (data.t[data.next_index[linked]] == data.t[linked] + 1).all()
    assert (linked == ~data.done).all()
    rows = np.arange(len(data))
    assert np.allclose(data.propensity, data.pi_log[rows, data.action], atol=1e-6)
    assert np.allclose(data.pi_log.sum(axis=1), 1.0, atol=1e-5)
    assert data.episode_returns().mean() == pytest.approx(result.summary()["return"])
    assert 1.0 < result.summary()["length"] < 8.0  # shoppers leave before the horizon

    pi_b = data.pi_log.astype(np.float64)
    assert seq_ope.pdis(data, pi_b).value == pytest.approx(result.summary()["return"], rel=1e-6)
    q, _ = off.fqe(data, pi_b, off.OfflineConfig(hidden=(32,), steps=3000, lr=2e-3))
    estimate = seq_ope.direct(q(data.feats), data, pi_b)
    assert estimate.value == pytest.approx(result.summary()["return"], abs=0.03)

    # Sessions end at different steps. An ended session pays nothing more and stays in the weighted
    # estimator's denominator, so for the logging policy itself (all weights one) the weighted
    # estimator is the logged return exactly, not the reward of the sessions that are still alive.
    assert seq_ope.wpdis(data, pi_b).value == pytest.approx(result.summary()["return"], rel=1e-6)
    # and for another policy both per-decision estimators land on its true simulator value
    uniform = np.full_like(pi_b, 1.0 / pi_b.shape[1])
    truth = rollout(env, UniformPolicy(), 20_000, seed=3).summary()
    for estimator in (seq_ope.pdis, seq_ope.wpdis):
        e = estimator(data, uniform)
        assert abs(e.value - truth["return"]) < 4 * np.hypot(e.se, truth["return_se"]), e.name

    # learned policies act in the simulator and keep every action possible
    bc, _ = off.fit_bc(data, off.OfflineConfig(hidden=(16,), steps=300))
    cql, _ = off.fit_q(data, off.OfflineConfig(hidden=(16,), steps=300), alpha=1.0)
    for policy in (ClonedPolicy(bc), QPolicy(cql, epsilon=0.1), UniformPolicy()):
        value = rollout(env, policy, 1500, seed=2).summary()
        assert np.isfinite(value["return"]) and value["n"] == 1500
        assert policy.probs(data.feats[:50]).min() > 0
    with pytest.raises(ValueError, match="deterministic"):
        QPolicy(cql, epsilon=0.0)
