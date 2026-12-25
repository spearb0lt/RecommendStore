"""Run the estimators on a simulated log, where the true answer is known. SIMULATED DATA.

`slate_estimates` and `single_estimates` turn a `SimLog` and a target `SlatePolicy` into the inputs
each estimator needs (conditional propensities, position marginals, action distributions, cross-fitted
reward models) and return every estimate. They are the code path of the unit tests and of the Lab's
off-policy evaluation page.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from reco.ope import estimators as est
from reco.ope.reward_model import crossfit_cascade_q, crossfit_q
from reco.sim.logs import SimLog
from reco.sim.policies import SlatePolicy, pool_features
from reco.sim.world import PublicItems

SLATE_ESTIMATORS = (
    "logged_mean",
    "dm",
    "slate_ips",
    "slate_ips_sn",
    "slate_iips",
    "slate_pbm",
    "slate_rips",
    "slate_rips_sn",
    "slate_cascade_dr",
)
SINGLE_ESTIMATORS = ("logged_mean", "dm", "ips", "snips", "clipped_ips", "dr", "switch_dr", "mips")


def _target_scores(log: SimLog, target: SlatePolicy) -> np.ndarray:
    if target.name in log.target_scores:
        return log.target_scores[target.name]
    if target.privileged:
        raise ValueError(f"scores of the privileged policy {target.name} must be stored when the log is made")
    return target.scores(log.obs())


def _logging_policy(log: SimLog) -> SlatePolicy:
    """A stand-in with the logging policy's exploration settings (its scores are in the log)."""
    return SlatePolicy(scorer=None, explore=log.explore, k=log.k, name=log.policy_name)  # type: ignore[arg-type]


def slate_estimates(
    log: SimLog,
    target: SlatePolicy,
    items: PublicItems,
    *,
    theta: np.ndarray | None = None,
    logged_propensity: np.ndarray | None = None,
    clip: float | None = None,
    l2: float = 1.0,
    seed: int = 0,
    **ci: Any,
) -> dict[str, est.Estimate]:
    """Every slate estimator on one log.

    theta              examination probabilities assumed by the position-based estimator; default 1/k
    logged_propensity  overrides the propensities stored in the log (to study wrong propensities)
    """
    k = log.k
    reward = log.reward
    p_log = log.propensity if logged_propensity is None else logged_propensity
    scores_t = _target_scores(log, target)
    p_target, cond = target.propensities(scores_t, log.order, full=True)
    logger = _logging_policy(log)
    m_log = logger.marginals(log.scores, log.order)
    m_target = target.marginals(scores_t, log.order)
    diag = np.arange(k)
    theta = np.power(np.arange(1, k + 1, dtype=np.float64), -1.0) if theta is None else np.asarray(theta)

    ratio = np.divide(p_target, p_log, out=np.zeros_like(p_target), where=p_log > 0)
    q_logged, q_expected = crossfit_cascade_q(
        pool_features(log.obs(), items), log.order, reward, cond, np.cumprod(ratio, axis=1), l2=l2, seed=seed
    )
    support = est.support_diagnostics(
        target.first_distribution(scores_t), logger.first_distribution(log.scores)
    )
    out = {
        "logged_mean": est.logged_mean(reward, **ci),
        "dm": est.direct_method(q_expected[:, 0], **ci),
        "slate_ips": est.slate_ips(reward, p_target, p_log, clip, **ci),
        "slate_ips_sn": est.slate_ips(reward, p_target, p_log, clip, self_normalised=True, **ci),
        "slate_iips": est.slate_iips(reward, m_target[:, diag, diag], m_log[:, diag, diag], clip, **ci),
        "slate_pbm": est.slate_pbm(reward, m_target, m_log, theta, clip, **ci),
        "slate_rips": est.slate_rips(reward, p_target, p_log, clip, **ci),
        "slate_rips_sn": est.slate_rips(reward, p_target, p_log, clip, self_normalised=True, **ci),
        "slate_cascade_dr": est.slate_cascade_dr(reward, p_target, p_log, q_logged, q_expected, clip, **ci),
    }
    for e in out.values():
        e.diagnostics.update({f"first_position_{name}": v for name, v in support.items()})
    return out


def single_estimates(
    log: SimLog,
    target: SlatePolicy,
    items: PublicItems,
    *,
    clip: float = 10.0,
    tau: float = 10.0,
    logged_propensity: np.ndarray | None = None,
    l2: float = 1.0,
    seed: int = 0,
    **ci: Any,
) -> dict[str, est.Estimate]:
    """Every one-action estimator on a log of one-item slates (K = 1)."""
    if log.k != 1:
        raise ValueError("single_estimates needs a log of one-item slates")
    reward = log.reward[:, 0]
    action = log.order[:, 0]
    rows = np.arange(len(log))
    scores_t = _target_scores(log, target)
    pi_target = target.first_distribution(scores_t)
    pi_log = _logging_policy(log).first_distribution(log.scores)
    p_log = log.propensity[:, 0] if logged_propensity is None else logged_propensity
    p_target = pi_target[rows, action]
    binary = bool(np.isin(reward, (0.0, 1.0)).all())
    q = crossfit_q(
        pool_features(log.obs(), items), action, reward, "logistic" if binary else "ridge", l2=l2, seed=seed
    )
    q_target = (pi_target * q).sum(axis=1)
    support = est.support_diagnostics(pi_target, pi_log)
    out = {
        "logged_mean": est.logged_mean(reward, **ci),
        "dm": est.direct_method(q_target, **ci),
        "ips": est.ips(reward, p_target, p_log, **ci),
        "snips": est.snips(reward, p_target, p_log, **ci),
        "clipped_ips": est.clipped_ips(reward, p_target, p_log, clip, **ci),
        "dr": est.doubly_robust(reward, p_target, p_log, q[rows, action], q_target, **ci),
        "switch_dr": est.switch_dr(reward, action, pi_target, pi_log, q, tau, **ci),
        "mips": est.mips(reward, action, pi_target, pi_log, items.cat_l1[log.candidates], **ci),
    }
    for e in out.values():
        e.diagnostics.update(support)
    return out
