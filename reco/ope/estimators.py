"""Off-policy estimators of a policy's value from logs of another policy.

Every function is pure: arrays in, one `Estimate` out. An `Estimate` carries the value, a standard
error, a confidence interval (normal approximation from the influence function, or a percentile
bootstrap over logged rows), the effective sample size of the importance weights and diagnostics
(largest weight, mean weight, share of clipped weights, support).

Notation: n logged rows, reward r, logging policy pi_0, target policy pi_e, importance weight
w = pi_e / pi_0. The mean of w over the log should be close to 1 when the propensities are right;
it is reported because a mean far from 1 is the cheapest symptom of wrong or missing propensities.

One action per row
    replay          Li, Chu, Langford, Wang, WSDM 2011 (arXiv 1003.5956), Algorithm 2. Unbiased for
                    logs of a uniformly random policy.
    ips             (1/n) sum r w. Strehl, Langford, Li, Kakade, NeurIPS 2010 (arXiv 1003.0120) eq. 2
                    in its unclipped form; Swaminathan and Joachims, NeurIPS 2015, eq. 2.
    clipped_ips     (1/n) sum r min(w, M). Swaminathan and Joachims 2015; biased downwards for
                    non-negative rewards (Strehl et al. 2010, Lemma 3.1, for the max(p, tau) form).
    snips           sum r w / sum w. Swaminathan and Joachims 2015, eq. 7. Consistent, not unbiased.
    direct_method   (1/n) sum_i sum_a pi_e(a|x_i) q(x_i, a). Dudik, Langford, Li, ICML 2011.
    doubly_robust   (1/n) sum_i [ w_i (r_i - q(x_i, a_i)) + sum_a pi_e(a|x_i) q(x_i, a) ].
                    Dudik et al. 2011, eq. 1; unbiased if either the propensities or q are exact.
    switch_dr       Wang, Agarwal, Dudik, ICML 2017 (arXiv 1612.01205), eq. 7 with DR in place of IPS
                    (the paper states that variant in words): the importance-weighted correction is
                    kept only where w <= tau. tau = 0 gives the direct method, tau = inf gives DR.
    mips            Saito and Joachims, ICML 2022 (arXiv 2202.06317), section 3: weights are ratios of
                    the marginal distributions of an action embedding. Unbiased when the action
                    affects the reward only through the embedding (their Assumption 3.2).

Ranked slates of K positions (notation of Kiyohara et al., WSDM 2022, arXiv 2202.01562, section 2.3)
    slate_ips       (1/n) sum_i w_i sum_k r_ik with w the ratio of whole-slate probabilities. The list
                    estimator of Li et al., KDD 2018 (arXiv 1804.10488), section 3.1. Unbiased with no
                    assumption on user behaviour; the weight is a product of K ratios.
    slate_iips      (1/n) sum_i sum_k r_ik pi_e(a_ik at k | x_i) / pi_0(a_ik at k | x_i), position
                    marginals. The item-position estimator of Li et al. 2018, section 3.2. Unbiased
                    when the reward at a position depends only on the item there.
    slate_pbm       Li et al. 2018, section 3.5: weight <theta, pi_e(a_ik, . | x)> / <theta, pi_0(a_ik, . | x)>
                    with theta the examination probabilities. Unbiased under a position-based click
                    model with the right theta.
    slate_rips      (1/n) sum_i sum_k r_ik w_i,1:k with w_1:k the product of the first k conditional
                    ratios. Unbiased under cascade behaviour (reward at k depends on positions up to
                    k). With `self_normalised=True` this is the reward-interaction estimator as
                    McInerney et al. defined it (KDD 2020, arXiv 2007.12986, eq. 6 and 7), without
                    their lookback capping.
    slate_cascade_dr  Kiyohara et al. 2022, section 3.1:
                    (1/n) sum_i sum_k [ w_1:k (r_k - Q_k(x, a_1:k)) + w_1:k-1 E_{a' ~ pi_e(.|x, a_1:k-1)} Q_k(x, a_1:k-1, a') ].
                    Unbiased under cascade behaviour for any Q (their Proposition 3.1).

The conditional propensities that `reco/explore/sampler.py` logs per position are exactly the
ingredients of slate_ips, slate_rips and slate_cascade_dr. slate_iips and slate_pbm need position
marginals, which are derived in `reco/ope/propensity.py`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

Z95 = 1.959963984540054


@dataclass(frozen=True)
class Estimate:
    name: str
    value: float
    se: float
    ci_low: float
    ci_high: float
    ci_method: str
    n: int
    ess: float
    diagnostics: dict[str, float] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    def covers(self, truth: float) -> bool:
        return self.ci_low <= truth <= self.ci_high


# --------------------------------------------------------------------------------------
# shared machinery
# --------------------------------------------------------------------------------------


def effective_sample_size(w: np.ndarray) -> float:
    """Kish's effective sample size, (sum w)^2 / sum w^2."""
    w = np.asarray(w, dtype=np.float64)
    s2 = float((w * w).sum())
    return float(w.sum() ** 2 / s2) if s2 > 0 else 0.0


def weight_diagnostics(w: np.ndarray, raw: np.ndarray | None = None) -> dict[str, float]:
    """ESS, largest and mean weight, and the share of weights changed by clipping (`raw` is unclipped)."""
    w = np.asarray(w, dtype=np.float64)
    n = max(len(w), 1)
    ess = effective_sample_size(w)
    out = {
        "ess": ess,
        "ess_share": ess / n,
        "max_weight": float(w.max()) if len(w) else 0.0,
        "mean_weight": float(w.mean()) if len(w) else 0.0,
        "share_clipped": 0.0,
    }
    if raw is not None:
        out["share_clipped"] = float((np.asarray(raw) > w + 1e-15).mean())
        out["max_weight_unclipped"] = float(np.max(raw))
    return out


def support_diagnostics(
    pi_target: np.ndarray, pi_log: np.ndarray, min_propensity: float = 0.0
) -> dict[str, float]:
    """How much of the target policy's probability sits on actions the log could not have produced.

    `unsupported_mass` is the mean over rows of sum_a pi_e(a|x) 1[pi_0(a|x) <= min_propensity]. Any
    value above zero means importance-weighted estimators are biased, whatever their variance.
    """
    pi_target = np.asarray(pi_target, dtype=np.float64)
    pi_log = np.asarray(pi_log, dtype=np.float64)
    missing = pi_log <= min_propensity
    positive = pi_log[pi_log > 0]
    return {
        "unsupported_mass": float((pi_target * missing).sum(axis=-1).mean()),
        "min_log_propensity": float(positive.min()) if positive.size else 0.0,
    }


def _clip(w: np.ndarray, clip: float | None) -> np.ndarray:
    return w if clip is None else np.minimum(w, clip)


def _point(num: np.ndarray, den: np.ndarray | None) -> float:
    if den is None:
        return float(num.sum() / len(num))
    d = den.sum(axis=0)
    return float(np.where(d > 0, num.sum(axis=0) / np.where(d > 0, d, 1.0), 0.0).sum())


def _summarise(
    name: str,
    num: np.ndarray,
    den: np.ndarray | None = None,
    *,
    weights: np.ndarray | None = None,
    raw_weights: np.ndarray | None = None,
    ci: str = "analytic",
    n_boot: int = 200,
    alpha: float = 0.05,
    seed: int = 0,
    diagnostics: dict[str, float] | None = None,
) -> Estimate:
    """value = mean_i sum_j num_ij, or sum_j (sum_i num_ij / sum_i den_ij) when `den` is given."""
    num = np.asarray(num, dtype=np.float64)
    if num.ndim == 1:
        num = num[:, None]
    if den is not None:
        den = np.asarray(den, dtype=np.float64)
        if den.ndim == 1:
            den = den[:, None]
    n = len(num)
    if n == 0:
        return Estimate(name, float("nan"), float("nan"), float("nan"), float("nan"), ci, 0, 0.0, {})
    value = _point(num, den)

    # influence function: for a ratio R = sum num / sum den, psi_i = (num_i - R den_i) / mean(den)
    if den is None:
        psi = num.sum(axis=1) - value
    else:
        d_mean = den.mean(axis=0)
        ratio = np.where(d_mean > 0, num.mean(axis=0) / np.where(d_mean > 0, d_mean, 1.0), 0.0)
        psi = ((num - ratio[None, :] * den) / np.where(d_mean > 0, d_mean, 1.0)[None, :]).sum(axis=1)
    se = float(psi.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0

    if ci == "bootstrap" and n > 1 and n_boot > 0:
        rng = np.random.default_rng(seed)
        boots = np.empty(n_boot)
        for b in range(n_boot):
            idx = rng.integers(0, n, n)
            boots[b] = _point(num[idx], None if den is None else den[idx])
        lo, hi = (float(q) for q in np.quantile(boots, [alpha / 2, 1 - alpha / 2]))
        method = f"percentile bootstrap ({n_boot} resamples)"
    else:
        z = Z95 if abs(alpha - 0.05) < 1e-12 else float(_norm_ppf(1 - alpha / 2))
        lo, hi = value - z * se, value + z * se
        method = "normal approximation"

    diag: dict[str, float] = {}
    ess = float(n)
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        r = None if raw_weights is None else np.asarray(raw_weights, dtype=np.float64)
        if w.ndim == 2:  # one weight per position: report the worst position
            per = [effective_sample_size(w[:, j]) for j in range(w.shape[1])]
            worst = int(np.argmin(per))
            diag = weight_diagnostics(w[:, worst], None if r is None else r[:, worst])
            diag["ess_first_position"] = per[0]
            diag["max_weight"] = float(w.max())
            if r is not None:
                diag["share_clipped"] = float((r > w + 1e-15).mean())
                diag["max_weight_unclipped"] = float(r.max())
        else:
            diag = weight_diagnostics(w, r)
        ess = diag["ess"]
    diag.update(diagnostics or {})
    return Estimate(name, value, se, lo, hi, method, n, ess, diag)


def _norm_ppf(q: float) -> float:
    from scipy.stats import norm

    return float(norm.ppf(q))


def _f(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def _weights(p_target: np.ndarray, p_log: np.ndarray) -> np.ndarray:
    """pi_e / pi_0, with 0/0 = 0 (the target never takes the action, so the row carries no weight)."""
    p_target, p_log = _f(p_target), _f(p_log)
    if np.any((p_log <= 0) & (p_target > 0)):
        raise ValueError(
            "a logged action has zero logging propensity but positive target probability: no support"
        )
    return np.divide(p_target, p_log, out=np.zeros_like(p_target), where=p_log > 0)


# --------------------------------------------------------------------------------------
# one action per row
# --------------------------------------------------------------------------------------


def logged_mean(reward: np.ndarray, **ci: Any) -> Estimate:
    """Mean logged reward per row: the value of the logging policy, not of the target. It is the
    baseline that ignores the policy change, reported so the size of the correction is visible."""
    r = _f(reward)
    return _summarise("logged_mean", r.sum(axis=1) if r.ndim == 2 else r, **ci)


def replay(reward: np.ndarray, match: np.ndarray, **ci: Any) -> Estimate:
    """Mean reward over the rows where the target policy would have taken the logged action.

    `match` is boolean for a deterministic target policy, or the target's probability of the logged
    action for a stochastic one. Valid for logs of a uniformly random policy.
    """
    m = _f(match)
    return _summarise("replay", _f(reward) * m, m, weights=m, **ci)


def ips(reward: np.ndarray, p_target: np.ndarray, p_log: np.ndarray, **ci: Any) -> Estimate:
    w = _weights(p_target, p_log)
    return _summarise("ips", _f(reward) * w, weights=w, **ci)


def clipped_ips(
    reward: np.ndarray, p_target: np.ndarray, p_log: np.ndarray, clip: float = 20.0, **ci: Any
) -> Estimate:
    raw = _weights(p_target, p_log)
    w = _clip(raw, clip)
    return _summarise("clipped_ips", _f(reward) * w, weights=w, raw_weights=raw, **ci)


def snips(reward: np.ndarray, p_target: np.ndarray, p_log: np.ndarray, **ci: Any) -> Estimate:
    w = _weights(p_target, p_log)
    return _summarise("snips", _f(reward) * w, w, weights=w, **ci)


def direct_method(q_target: np.ndarray, **ci: Any) -> Estimate:
    """`q_target[i]` is sum_a pi_e(a|x_i) q(x_i, a): the reward model averaged over the target policy."""
    return _summarise("dm", _f(q_target), **ci)


def doubly_robust(
    reward: np.ndarray,
    p_target: np.ndarray,
    p_log: np.ndarray,
    q_logged: np.ndarray,
    q_target: np.ndarray,
    clip: float | None = None,
    **ci: Any,
) -> Estimate:
    raw = _weights(p_target, p_log)
    w = _clip(raw, clip)
    num = w * (_f(reward) - _f(q_logged)) + _f(q_target)
    return _summarise("dr", num, weights=w, raw_weights=raw if clip is not None else None, **ci)


def switch_dr(
    reward: np.ndarray,
    action: np.ndarray,
    pi_target: np.ndarray,
    pi_log: np.ndarray,
    q_hat: np.ndarray,
    tau: float = 20.0,
    **ci: Any,
) -> Estimate:
    """`pi_target`, `pi_log` and `q_hat` are [n, actions]; `action` is the logged action index."""
    rows = np.arange(len(action))
    a = np.asarray(action, dtype=np.int64)
    pi_target, q_hat = _f(pi_target), _f(q_hat)
    raw = _weights(pi_target[rows, a], _f(pi_log)[rows, a])
    keep = raw <= tau
    w = np.where(keep, raw, 0.0)
    num = (pi_target * q_hat).sum(axis=1) + w * (_f(reward) - q_hat[rows, a])
    est = _summarise("switch_dr", num, weights=w, **ci)
    est.diagnostics.update(
        {"share_clipped": float((~keep).mean()), "max_weight_unclipped": float(raw.max()), "tau": float(tau)}
    )
    return est


def mips(
    reward: np.ndarray,
    action: np.ndarray,
    pi_target: np.ndarray,
    pi_log: np.ndarray,
    embedding: np.ndarray,
    **ci: Any,
) -> Estimate:
    """Marginalised IPS with a deterministic categorical embedding of the actions.

    `embedding` is [actions] (the same for every row) or [n, actions] (a row's pool has its own items);
    entries are non-negative integer codes, for example item categories. The weight of a row is the
    target's probability of the logged action's code divided by the logging policy's.
    """
    a = np.asarray(action, dtype=np.int64)
    pi_target, pi_log = _f(pi_target), _f(pi_log)
    emb = np.asarray(embedding, dtype=np.int64)
    if emb.ndim == 1:
        emb = np.broadcast_to(emb, pi_target.shape)
    rows = np.arange(len(a))
    same = emb == emb[rows, a][:, None]
    w = _weights((pi_target * same).sum(axis=1), (pi_log * same).sum(axis=1))
    return _summarise("mips", _f(reward) * w, weights=w, **ci)


# --------------------------------------------------------------------------------------
# ranked slates
# --------------------------------------------------------------------------------------


def _positionwise(
    name: str,
    reward: np.ndarray,
    raw: np.ndarray,
    clip: float | None,
    self_normalised: bool,
    extra: dict[str, float] | None = None,
    **ci: Any,
) -> Estimate:
    w = _clip(raw, clip)
    num = _f(reward) * w
    return _summarise(
        name + ("_sn" if self_normalised else ""),
        num,
        w if self_normalised else None,
        weights=w,
        raw_weights=raw if clip is not None else None,
        diagnostics=extra,
        **ci,
    )


def slate_ips(
    reward: np.ndarray,
    p_target: np.ndarray,
    p_log: np.ndarray,
    clip: float | None = None,
    self_normalised: bool = False,
    **ci: Any,
) -> Estimate:
    """`reward`, `p_target`, `p_log` are [n, K]; the propensities are conditional, as logged."""
    raw = np.prod(_weights(p_target, p_log), axis=1)
    w = _clip(raw, clip)
    num = _f(reward).sum(axis=1) * w
    return _summarise(
        "slate_ips" + ("_sn" if self_normalised else ""),
        num,
        w if self_normalised else None,
        weights=w,
        raw_weights=raw if clip is not None else None,
        **ci,
    )


def slate_iips(
    reward: np.ndarray,
    m_target: np.ndarray,
    m_log: np.ndarray,
    clip: float | None = None,
    self_normalised: bool = False,
    **ci: Any,
) -> Estimate:
    """`m_target`, `m_log` are [n, K] position marginals of the logged items (not the logged conditionals)."""
    return _positionwise("slate_iips", reward, _weights(m_target, m_log), clip, self_normalised, **ci)


def slate_pbm(
    reward: np.ndarray,
    target_marginals: np.ndarray,
    log_marginals: np.ndarray,
    theta: np.ndarray,
    clip: float | None = None,
    self_normalised: bool = False,
    **ci: Any,
) -> Estimate:
    """`*_marginals` are [n, K, K]: probability that the item logged at position k is shown at each position.

    `theta` is the examination probability per position that the estimator assumes.
    """
    theta = _f(theta)
    raw = _weights(_f(target_marginals) @ theta, _f(log_marginals) @ theta)
    return _positionwise("slate_pbm", reward, raw, clip, self_normalised, **ci)


def slate_rips(
    reward: np.ndarray,
    p_target: np.ndarray,
    p_log: np.ndarray,
    clip: float | None = None,
    self_normalised: bool = False,
    **ci: Any,
) -> Estimate:
    raw = np.cumprod(_weights(p_target, p_log), axis=1)
    return _positionwise("slate_rips", reward, raw, clip, self_normalised, **ci)


def slate_cascade_dr(
    reward: np.ndarray,
    p_target: np.ndarray,
    p_log: np.ndarray,
    q_logged: np.ndarray,
    q_expected: np.ndarray,
    clip: float | None = None,
    **ci: Any,
) -> Estimate:
    """`q_logged[i, k]` is Q_k at the logged prefix; `q_expected[i, k]` is its mean over the target's
    choice at position k given the logged prefix a_1:k-1. Q_k predicts the reward from position k on."""
    raw = np.cumprod(_weights(p_target, p_log), axis=1)
    w = _clip(raw, clip)
    w_prev = np.concatenate([np.ones((len(w), 1)), w[:, :-1]], axis=1)
    num = w * (_f(reward) - _f(q_logged)) + w_prev * _f(q_expected)
    return _summarise("slate_cascade_dr", num, weights=w, raw_weights=raw if clip is not None else None, **ci)
