"""Off-policy estimators for whole sessions. NumPy only.

`reco.ope` estimates the value of one request. A session is a sequence of requests, and the
importance weight of a session is the product of the per-request ratios, so the effective sample
size falls with the length of the session. That fall is the main thing these estimators are here to
show next to fitted Q evaluation and the simulator's truth.

Notation: rho_t = pi_e(a_t | s_t) / pi_b(a_t | s_t), rho_1:t = prod_{u <= t} rho_u.

    is_trajectory   V = (1/n) sum_i rho_1:T_i * sum_t gamma^t r_t                 (ordinary IS)
    pdis            V = (1/n) sum_i sum_t gamma^t rho_1:t r_t                     (per-decision IS)
                    Precup, Sutton, Singh, ICML 2000; in this value form it is eq. 5 of Jiang and Li
                    (ICML 2016, arXiv 1511.03722). Unbiased with exact propensities.
    wpdis           V = sum_t gamma^t * sum_i rho_1:t r_t / sum_i rho_1:min(t, T_i)  (weighted per-decision)
                    A session that has ended pays reward 0 from then on and stays in the denominator
                    with the weight it ended with. Dropping ended sessions from the denominator would
                    estimate the reward of the sessions that survive to step t, which is a different
                    and larger number whenever leaving depends on what was shown. Consistent, not
                    unbiased; lower variance.
    sequential_dr   V_DR^0 = 0;  V_DR^{H+1-t} = V_hat(s_t) + rho_t (r_t + gamma V_DR^{H-t} - Q_hat(s_t, a_t)),
                    V_hat(s) = sum_a pi_e(a|s) Q_hat(s, a).  Jiang and Li 2016, eq. 10. Unbiased for
                    any Q_hat that does not depend on the sessions it corrects.

Every function returns `reco.ope.estimators.Estimate`. The effective sample size is Kish's, computed
from the whole-session weights rho_1:T; `ess_by_step` in the diagnostics shows it per step.
"""

from __future__ import annotations

import numpy as np

from reco.ope.estimators import Estimate, _summarise, effective_sample_size
from reco.rl.sessions import Transitions


def cumulative_weights(data: Transitions, pi_e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(rho_t, rho_1:t) for every logged row. `pi_e` is [n, M], the target's distribution per state."""
    rows = np.arange(len(data))
    rho = pi_e[rows, data.action] / data.propensity
    cum = rho.copy()
    for t in range(int(data.t.max()) + 1 if len(data) else 0):  # forwards in time, one step at a time
        src = np.flatnonzero((data.t == t) & (data.next_index >= 0))
        cum[data.next_index[src]] = cum[src] * rho[data.next_index[src]]
    return rho, cum


def _session_weights(data: Transitions, cum: np.ndarray) -> np.ndarray:
    final = np.ones(data.n_episodes)
    last = (data.next_index < 0) | data.done
    final[data.episode[last]] = cum[last]
    return final


def _diagnostics(data: Transitions, cum: np.ndarray) -> dict[str, float]:
    final = _session_weights(data, cum)
    diag = {
        "ess": effective_sample_size(final),
        "ess_share": effective_sample_size(final) / max(data.n_episodes, 1),
        "max_weight": float(final.max()),
        "mean_weight": float(final.mean()),
    }
    for t in range(int(data.t.max()) + 1):
        at = data.t == t
        if at.sum() > 1:
            diag[f"ess_step_{t}"] = effective_sample_size(cum[at])
    return diag


def _finish(name: str, per_session: np.ndarray, data: Transitions, cum: np.ndarray, **ci) -> Estimate:
    e = _summarise(name, per_session, **ci)
    diag = _diagnostics(data, cum)
    return Estimate(name, e.value, e.se, e.ci_low, e.ci_high, e.ci_method, e.n, diag["ess"], diag)


def logged_return(data: Transitions, gamma: float = 1.0, **ci) -> Estimate:
    """Mean logged return: the value of the logging policy, not of any target."""
    return _summarise("logged_return", data.episode_returns(gamma), **ci)


def is_trajectory(data: Transitions, pi_e: np.ndarray, gamma: float = 1.0, **ci) -> Estimate:
    _, cum = cumulative_weights(data, pi_e)
    return _finish("is", _session_weights(data, cum) * data.episode_returns(gamma), data, cum, **ci)


def pdis(data: Transitions, pi_e: np.ndarray, gamma: float = 1.0, **ci) -> Estimate:
    _, cum = cumulative_weights(data, pi_e)
    per = np.zeros(data.n_episodes)
    np.add.at(per, data.episode, cum * data.reward * np.power(gamma, data.t))
    return _finish("pdis", per, data, cum, **ci)


def wpdis(data: Transitions, pi_e: np.ndarray, gamma: float = 1.0) -> Estimate:
    """Weighted per-decision IS. The interval is a normal approximation from the per-step ratio
    estimators' influence functions, summed per session."""
    _, cum = cumulative_weights(data, pi_e)
    value = 0.0
    influence = np.zeros(data.n_episodes)
    carried = np.ones(data.n_episodes)  # each session's weight at its latest step so far
    for t in range(int(data.t.max()) + 1):
        at = np.flatnonzero(data.t == t)
        carried[data.episode[at]] = cum[at]
        total = float(carried.sum())
        if total <= 0:
            continue
        ratio = float((cum[at] * data.reward[at]).sum() / total)
        value += gamma**t * ratio
        step = -ratio * carried
        step[data.episode[at]] += cum[at] * data.reward[at]
        influence += gamma**t * step / (total / data.n_episodes)
    se = float(influence.std(ddof=1) / np.sqrt(data.n_episodes))
    diag = _diagnostics(data, cum)
    return Estimate(
        "wpdis",
        value,
        se,
        value - 1.96 * se,
        value + 1.96 * se,
        "normal approximation",
        data.n_episodes,
        diag["ess"],
        diag,
    )


def sequential_dr(
    data: Transitions, pi_e: np.ndarray, q_hat: np.ndarray, gamma: float = 1.0, **ci
) -> Estimate:
    """`q_hat` is [n, M]: the model's Q-value of every candidate at every logged state."""
    rho, cum = cumulative_weights(data, pi_e)
    rows = np.arange(len(data))
    v_hat = (pi_e * q_hat).sum(axis=1)
    v_dr = np.zeros(len(data))
    for t in range(int(data.t.max()), -1, -1):  # backwards in time, one step at a time
        at = np.flatnonzero(data.t == t)
        nxt = data.next_index[at]
        future = np.where((nxt >= 0) & ~data.done[at], v_dr[np.maximum(nxt, 0)], 0.0)
        v_dr[at] = v_hat[at] + rho[at] * (data.reward[at] + gamma * future - q_hat[at, data.action[at]])
    per = np.zeros(data.n_episodes)
    start = data.start
    per[data.episode[start]] = v_dr[rows[start]]
    return _finish("sequential_dr", per, data, cum, **ci)


def direct(q_hat: np.ndarray, data: Transitions, pi_e: np.ndarray, **ci) -> Estimate:
    """The model-based estimate: mean over session starts of sum_a pi_e(a|s0) Q_hat(s0, a). With
    Q_hat from fitted Q evaluation this is the FQE estimate."""
    start = data.start
    return _summarise("fqe", (pi_e[start] * q_hat[start]).sum(axis=1), **ci)
