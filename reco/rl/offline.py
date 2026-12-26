"""R3: offline reinforcement learning on logged one-slot sessions. NumPy only. SIMULATED DATA.

A logged transition is (s, a, r, s', done): s is the request (the features of each of the M
candidates, including what the session has shown so far), a is the candidate that was shown, r the
reward, s' the same shopper's next request, done when the shopper left or the horizon was reached.
Q(s, a) is one network applied to the feature vector of candidate a in state s.

    behaviour cloning   minimise the cross-entropy of the logged action under softmax_a f(s, a).
    double DQN          y = r + gamma * Q_target(s', argmax_a Q(s', a));  loss 1/2 (Q(s, a) - y)^2.
                        van Hasselt, Guez, Silver, AAAI 2016 (arXiv 1509.06461). No correction for
                        the data being logged: this is the baseline that is expected to fail when the
                        log does not cover the actions it prefers.
    discrete CQL        the double-DQN loss plus alpha * ( log sum_a exp Q(s, a) - Q(s, a_logged) ).
                        Kumar, Zhou, Tucker, Levine, NeurIPS 2020 (arXiv 2006.04779), the CQL(H)
                        objective (their eq. 4) with the Bellman optimality backup their Algorithm 1
                        prescribes for Q-learning. The paper builds the discrete variant on QR-DQN;
                        here it sits on double DQN. Their Atari settings use alpha between 0.5 and 4.
    discrete BCQ        y = r + gamma * Q_target(s', a'),  a' = argmax over the allowed actions of
                        Q(s', a), allowed = { a : G(a|s') / max_b G(b|s') > tau }, Huber loss.
                        Fujimoto, Conti, Ghavamzadeh, Pineau, 2019 (arXiv 1910.01708), eq. 17 to 19,
                        tau = 0.3 as in the paper. G is the behaviour-cloning network, trained
                        separately here (the paper trains Q and G as two heads of one network and
                        adds a 0.01 x logits^2 penalty to G; neither is done here).
    fitted Q evaluation the value of a given policy pi from logged data: iterate
                        Q <- argmin (Q(s, a) - (r + gamma * sum_a' pi(a'|s') Q_target(s', a')))^2.
                        Le, Voloshin, Yue, ICML 2019 (arXiv 1903.08738), Algorithm 3, written there
                        for a deterministic policy; the expectation over pi is the stochastic form.

All of them use a target network that is replaced by the online network every `target_every` steps.

The value an algorithm's own Q-function assigns to its policy (`own_value`) is reported only to show
how wrong it can be. Policies are judged by Monte Carlo return in the simulator, and estimated from
logs by a separately fitted FQE model and by importance sampling (`reco.rl.seq_ope`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from reco.rl.qmodels import MLP, Adam, bcq_allowed, softmax
from reco.rl.sessions import Transitions


@dataclass(frozen=True)
class OfflineConfig:
    hidden: tuple[int, ...] = (64, 64)
    lr: float = 1e-3
    lr_final: float = 0.1  # the step size falls linearly to this share of `lr`, which averages out SGD noise
    batch: int = 256
    steps: int = 4000
    gamma: float = 1.0
    target_every: int = 200
    seed: int = 0


def _lr(cfg: OfflineConfig, step: int) -> float:
    return cfg.lr * (1.0 - (1.0 - cfg.lr_final) * step / max(cfg.steps - 1, 1))


def _logsumexp(z: np.ndarray) -> np.ndarray:
    top = z.max(axis=1, keepdims=True)
    return (top + np.log(np.exp(z - top).sum(axis=1, keepdims=True)))[:, 0]


def fit_bc(data: Transitions, cfg: OfflineConfig | None = None) -> tuple[MLP, dict[str, Any]]:
    """Behaviour cloning. Returns the logit network and the final mean cross-entropy."""
    cfg = cfg or OfflineConfig()
    rng = np.random.default_rng(cfg.seed)
    net = MLP(data.feats.shape[2], cfg.hidden, cfg.seed).fit_scaler(data.feats)
    opt = Adam(net.params(), cfg.lr)
    n = len(data)
    losses: list[float] = []
    for step in range(cfg.steps):
        opt.lr = _lr(cfg, step)
        idx = rng.integers(0, n, cfg.batch)
        z, acts = net.forward(data.feats[idx], cache=True)
        p = softmax(z)
        rows = np.arange(len(idx))
        losses.append(float(-np.log(np.maximum(p[rows, data.action[idx]], 1e-300)).mean()))
        p[rows, data.action[idx]] -= 1.0
        opt.step(net.backward(acts, p / len(idx)))
    return net, {"cross_entropy": float(np.mean(losses[-200:])), "steps": cfg.steps}


def _next(data: Transitions, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nxt = data.next_index[idx]
    return data.feats[np.maximum(nxt, 0)], (nxt >= 0) & ~data.done[idx]


def fit_q(
    data: Transitions,
    cfg: OfflineConfig | None = None,
    *,
    alpha: float = 0.0,
    behaviour: MLP | None = None,
    threshold: float | None = None,
) -> tuple[MLP, dict[str, Any]]:
    """Double DQN (default), discrete CQL (`alpha` > 0) or discrete BCQ (`behaviour` and `threshold`)."""
    cfg = cfg or OfflineConfig()
    rng = np.random.default_rng(cfg.seed)
    net = MLP(data.feats.shape[2], cfg.hidden, cfg.seed).fit_scaler(data.feats)
    target = net.copy()
    opt = Adam(net.params(), cfg.lr)
    n = len(data)
    bcq = behaviour is not None and threshold is not None
    td_hist: list[float] = []
    gap_hist: list[float] = []
    for step in range(cfg.steps):
        if step % cfg.target_every == 0:
            target = net.copy()
        opt.lr = _lr(cfg, step)
        idx = rng.integers(0, n, cfg.batch)
        rows = np.arange(len(idx))
        a = data.action[idx]
        next_feats, alive = _next(data, idx)
        q_next = net(next_feats)
        if bcq:
            q_next = np.where(bcq_allowed(softmax(behaviour(next_feats)), threshold), q_next, -np.inf)
        a_star = np.argmax(q_next, axis=1)
        y = data.reward[idx] + cfg.gamma * alive * target(next_feats)[rows, a_star]
        q, acts = net.forward(data.feats[idx], cache=True)
        err = q[rows, a] - y
        dout = np.zeros_like(q)
        dout[rows, a] = np.clip(err, -1.0, 1.0) if bcq else err  # Huber (kappa = 1) for BCQ
        if alpha > 0.0:
            reg = softmax(q)
            reg[rows, a] -= 1.0
            dout += alpha * reg
            gap_hist.append(float((_logsumexp(q) - q[rows, a]).mean()))
        opt.step(net.backward(acts, dout / len(idx)))
        td_hist.append(float(np.abs(err).mean()))
    info = {
        "td_error": float(np.mean(td_hist[-200:])),
        "cql_gap": float(np.mean(gap_hist[-200:])) if gap_hist else None,
        "alpha": alpha,
        "threshold": threshold if bcq else None,
        "steps": cfg.steps,
    }
    return net, info


def fqe(data: Transitions, pi: np.ndarray, cfg: OfflineConfig | None = None) -> tuple[MLP, dict[str, Any]]:
    """Fitted Q evaluation of the policy with action probabilities `pi` [n, M] at every logged state."""
    cfg = cfg or OfflineConfig()
    rng = np.random.default_rng(cfg.seed)
    net = MLP(data.feats.shape[2], cfg.hidden, cfg.seed).fit_scaler(data.feats)
    target = net.copy()
    opt = Adam(net.params(), cfg.lr)
    n = len(data)
    td_hist: list[float] = []
    for step in range(cfg.steps):
        if step % cfg.target_every == 0:
            target = net.copy()
        opt.lr = _lr(cfg, step)
        idx = rng.integers(0, n, cfg.batch)
        rows = np.arange(len(idx))
        a = data.action[idx]
        nxt = data.next_index[idx]
        alive = (nxt >= 0) & ~data.done[idx]
        v_next = (pi[np.maximum(nxt, 0)] * target(data.feats[np.maximum(nxt, 0)])).sum(axis=1)
        y = data.reward[idx] + cfg.gamma * alive * v_next
        q, acts = net.forward(data.feats[idx], cache=True)
        err = q[rows, a] - y
        dout = np.zeros_like(q)
        dout[rows, a] = err
        opt.step(net.backward(acts, dout / len(idx)))
        td_hist.append(float(np.abs(err).mean()))
    return net, {"td_error": float(np.mean(td_hist[-200:])), "steps": cfg.steps}


def fqe_vector(
    data: Transitions, rewards: np.ndarray, pi: np.ndarray, cfg: OfflineConfig | None = None
) -> tuple[MLP, np.ndarray, dict[str, Any]]:
    """Fitted Q evaluation of one policy for several reward signals at once.

    `rewards` is [n, k]: one column per signal. One network with k outputs per candidate is fitted, each
    output with its own Bellman target, so the cost is that of one evaluation instead of k. Every
    signal is divided by its standard deviation over the log before fitting, so that a signal with a
    large range does not dominate the shared layers. Returns the network, the k scales (multiply the
    network's outputs by them to get values in the signals' own units) and the training summary.
    """
    cfg = cfg or OfflineConfig()
    rewards = np.asarray(rewards, dtype=np.float64)
    if rewards.ndim != 2 or len(rewards) != len(data):
        raise ValueError(f"rewards must be [{len(data)}, k]; got {rewards.shape}")
    k = rewards.shape[1]
    std = rewards.std(axis=0)
    scale = np.where(std > 1e-9, std, 1.0)
    scaled = rewards / scale
    rng = np.random.default_rng(cfg.seed)
    net = MLP(data.feats.shape[2], cfg.hidden, cfg.seed, n_out=k).fit_scaler(data.feats)
    target = net.copy()
    opt = Adam(net.params(), cfg.lr)
    n = len(data)
    td_hist: list[float] = []
    for step in range(cfg.steps):
        if step % cfg.target_every == 0:
            target = net.copy()
        opt.lr = _lr(cfg, step)
        idx = rng.integers(0, n, cfg.batch)
        rows = np.arange(len(idx))
        a = data.action[idx]
        nxt = data.next_index[idx]
        alive = (nxt >= 0) & ~data.done[idx]
        nxt = np.maximum(nxt, 0)
        q_next = target(data.feats[nxt]).reshape(len(idx), -1, k)
        v_next = (pi[nxt][:, :, None] * q_next).sum(axis=1)
        y = scaled[idx] + cfg.gamma * alive[:, None] * v_next
        q, acts = net.forward(data.feats[idx], cache=True)
        q = q.reshape(len(idx), -1, k)
        err = q[rows, a] - y
        dout = np.zeros_like(q)
        dout[rows, a] = err
        opt.step(net.backward(acts, dout / len(idx)))
        td_hist.append(float(np.abs(err).mean()))
    return net, scale, {"td_error": float(np.mean(td_hist[-200:])), "steps": cfg.steps, "signals": k}


def start_values(
    q: MLP, scale: np.ndarray, data: Transitions, pi: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """For a network of `fqe_vector`: the mean over logged session starts of sum_a pi(a|s0) Q_j(s0, a)
    for every signal j, in the signal's own units, and its standard error over sessions."""
    start = np.flatnonzero(data.start)
    qs = q(data.feats[start]).reshape(len(start), -1, len(scale))
    v = (pi[start][:, :, None] * qs).sum(axis=1) * scale
    return v.mean(axis=0), v.std(axis=0, ddof=1) / np.sqrt(len(v))


def start_value(q: MLP, data: Transitions, pi: np.ndarray | None = None) -> tuple[float, float]:
    """Mean over logged session starts of sum_a pi(a|s0) Q(s0, a), or of max_a Q(s0, a) when `pi` is
    None, with its standard error over sessions."""
    start = np.flatnonzero(data.start)
    qs = q(data.feats[start])
    v = qs.max(axis=1) if pi is None else (pi[start] * qs).sum(axis=1)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


def policy_probs(policy: Any, data: Transitions, batch: int = 20_000) -> np.ndarray:
    """A policy's action probabilities at every logged state, [n, M]."""
    out = np.empty(data.feats.shape[:2], dtype=np.float64)
    for start in range(0, len(data), batch):
        out[start : start + batch] = policy.probs(data.feats[start : start + batch], None)
    return out
