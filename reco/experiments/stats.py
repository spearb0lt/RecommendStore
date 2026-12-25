"""The statistics of an A/B test. Formulas and sources are in docs/experiments.md.

    srm_check            chi-square goodness of fit of exposure counts against the configured split
    welch                two-sample test on per-visitor values (unequal variances)
    ratio_moments        a ratio of means with its delta-method variance (per-impression metrics)
    cuped                variance reduction with a pre-experiment covariate
    msprt_*              mixture sequential probability ratio test: always-valid p-values and intervals
    sign_test            exact two-sided binomial test of wins against losses

The moment-based functions take an `axis`, so a simulation can run thousands of replications of a
test in one call; the same code analyses one real experiment.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import stats as sps

# Fabijan et al. (Microsoft ExP, 2020): "The threshold that we use is conservative to reduce the
# likelihood of false positives: p-value < 0.0005."
SRM_THRESHOLD = 0.0005


# ------------------------------------------------------------------ small helpers


def wilson_interval(k: Any, n: Any, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Wilson score interval for a binomial proportion (used for Monte-Carlo error bars)."""
    k = np.asarray(k, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    z = float(sps.norm.ppf(1 - alpha / 2))
    safe = np.maximum(n, 1.0)
    p = k / safe
    centre = (p + z * z / (2 * safe)) / (1 + z * z / safe)
    half = z * np.sqrt(p * (1 - p) / safe + z * z / (4 * safe * safe)) / (1 + z * z / safe)
    return np.clip(centre - half, 0.0, 1.0), np.clip(centre + half, 0.0, 1.0)


def sample_size_two_proportions(p1: float, p2: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Visitors per arm for a two-sided test of two proportions (normal approximation)."""
    z = sps.norm.ppf(1 - alpha / 2) + sps.norm.ppf(power)
    return math.ceil(z * z * (p1 * (1 - p1) + p2 * (1 - p2)) / (p2 - p1) ** 2)


def sample_size_mean(sd: float, delta: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Visitors per arm to detect an absolute difference `delta` in a mean with standard deviation `sd`."""
    if not (delta and math.isfinite(sd)):
        return 0
    z = sps.norm.ppf(1 - alpha / 2) + sps.norm.ppf(power)
    return math.ceil(2 * z * z * sd * sd / (delta * delta))


# ------------------------------------------------------------------ sample-ratio mismatch


@dataclass
class SrmResult:
    checked: bool
    observed: list[int]
    expected: list[float]
    chi2: float | None
    dof: int
    p_value: float | None
    mismatch: bool
    threshold: float
    note: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def srm_check(counts: Sequence[int], shares: Sequence[float], threshold: float = SRM_THRESHOLD) -> SrmResult:
    """Do the exposure counts fit the configured split? Pearson's chi-square goodness of fit.

    A mismatch means the assignment or the logging is broken, and that no metric of the experiment can
    be trusted until the cause is found. The test is not run while an expected count is below 5,
    where the chi-square approximation does not hold.
    """
    obs = np.asarray(counts, dtype=np.float64)
    w = np.asarray(shares, dtype=np.float64)
    if len(obs) != len(w) or len(obs) < 2:
        return SrmResult(False, [int(c) for c in obs], [], None, 0, None, False, threshold, "one group only")
    exp = obs.sum() * w / w.sum()
    expected = [float(e) for e in exp]
    if obs.sum() == 0 or exp.min() < 5:
        note = "too few visitors to test (an expected count is below 5)"
        return SrmResult(
            False, [int(c) for c in obs], expected, None, len(obs) - 1, None, False, threshold, note
        )
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    p = float(sps.chi2.sf(chi2, len(obs) - 1))
    return SrmResult(True, [int(c) for c in obs], expected, chi2, len(obs) - 1, p, p < threshold, threshold)


def srm_p_values(counts: np.ndarray, shares: Sequence[float]) -> np.ndarray:
    """The same test for many experiments at once: `counts` is [..., groups]."""
    obs = np.asarray(counts, dtype=np.float64)
    w = np.asarray(shares, dtype=np.float64)
    exp = obs.sum(axis=-1, keepdims=True) * w / w.sum()
    return sps.chi2.sf(((obs - exp) ** 2 / exp).sum(axis=-1), obs.shape[-1] - 1)


# ------------------------------------------------------------------ fixed-horizon tests


@dataclass
class Effect:
    """Treatment against control for one metric."""

    control: float
    treatment: float
    diff: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    n_control: int
    n_treatment: int
    method: str
    rel: float | None = None  # diff / control
    rel_ci_low: float | None = None
    rel_ci_high: float | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def moments(y: np.ndarray, axis: int = -1) -> tuple[np.ndarray, np.ndarray]:
    """Mean and variance of the mean along `axis`."""
    y = np.asarray(y, dtype=np.float64)
    return y.mean(axis=axis), y.var(axis=axis, ddof=1) / y.shape[axis]


def z_from_moments(
    mean_c: Any, var_c: Any, mean_t: Any, var_t: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Difference of two independent estimates given each one's value and variance:
    (difference, standard error, two-sided normal p-value). Where the standard error is zero the
    p-value is 1 for a zero difference."""
    diff = np.asarray(mean_t, dtype=np.float64) - np.asarray(mean_c, dtype=np.float64)
    se = np.sqrt(np.asarray(var_c, dtype=np.float64) + np.asarray(var_t, dtype=np.float64))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, diff / se, 0.0)
    return diff, se, 2 * sps.norm.sf(np.abs(z))


def _effect(
    mean_c: float,
    var_c: float,
    n_c: int,
    mean_t: float,
    var_t: float,
    n_t: int,
    alpha: float,
    method: str,
    dof: float | None = None,
) -> Effect:
    """`var_*` are variances of the two estimates (already divided by n)."""
    diff = mean_t - mean_c
    se = math.sqrt(max(var_c + var_t, 0.0))
    if se > 0:
        dist = sps.t(dof) if dof is not None and math.isfinite(dof) and dof > 0 else sps.norm
        crit = float(dist.ppf(1 - alpha / 2))
        p = float(2 * dist.sf(abs(diff / se)))
    else:
        crit, p = 0.0, 1.0
    out = Effect(
        control=mean_c, treatment=mean_t, diff=diff, se=se, ci_low=diff - crit * se, ci_high=diff + crit * se,
        p_value=p, n_control=int(n_c), n_treatment=int(n_t), method=method,
    )  # fmt: skip
    if mean_c > 0:
        # relative lift T/C - 1 for independent arms, by the delta method
        rel_se = math.sqrt(max(var_t / mean_c**2 + mean_t**2 * var_c / mean_c**4, 0.0))
        out.rel = diff / mean_c
        out.rel_ci_low, out.rel_ci_high = out.rel - crit * rel_se, out.rel + crit * rel_se
    return out


def welch(y_c: np.ndarray, y_t: np.ndarray, alpha: float = 0.05, method: str = "welch") -> Effect:
    """Two-sample t-test with unequal variances on one value per visitor."""
    y_c, y_t = np.asarray(y_c, dtype=np.float64), np.asarray(y_t, dtype=np.float64)
    n_c, n_t = len(y_c), len(y_t)
    if n_c < 2 or n_t < 2:
        nan = float("nan")
        mc = float(y_c.mean()) if n_c else nan
        mt = float(y_t.mean()) if n_t else nan
        return Effect(mc, mt, mt - mc, nan, nan, nan, nan, n_c, n_t, method)
    vc, vt = float(y_c.var(ddof=1)) / n_c, float(y_t.var(ddof=1)) / n_t
    dof = (vc + vt) ** 2 / (vc**2 / (n_c - 1) + vt**2 / (n_t - 1)) if vc + vt > 0 else None
    return _effect(float(y_c.mean()), vc, n_c, float(y_t.mean()), vt, n_t, alpha, method, dof)


# ------------------------------------------------------------------ ratio metrics (delta method)


def ratio_moments(num: np.ndarray, den: np.ndarray, axis: int = -1) -> tuple[np.ndarray, np.ndarray]:
    """A ratio of means R = mean(num) / mean(den) and its variance by the delta method.

    `num` and `den` are per-visitor totals (clicks and impressions of each visitor). Visitors are
    independent; the impressions of one visitor are not, which is why the per-impression binomial
    variance is too small. Deng, Knoblich and Lu (KDD 2018), equation 6:

        Var(R) ~ (1 / (n mu_den^2)) (var_num - 2 R cov + R^2 var_den)  =  Var(num - R den) / (n mu_den^2)
    """
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    n = num.shape[axis]
    mu_den = den.mean(axis=axis)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = num.mean(axis=axis) / mu_den
        lin = num - np.expand_dims(ratio, axis) * den
        var = lin.var(axis=axis, ddof=1) / (n * mu_den**2)
    return ratio, var


def ratio_test(
    num_c: np.ndarray, den_c: np.ndarray, num_t: np.ndarray, den_t: np.ndarray, alpha: float = 0.05
) -> Effect:
    """Difference of two ratio metrics, each with its delta-method variance."""
    n_c, n_t = len(num_c), len(num_t)
    if n_c < 2 or n_t < 2 or float(np.sum(den_c)) <= 0 or float(np.sum(den_t)) <= 0:
        nan = float("nan")
        return Effect(nan, nan, nan, nan, nan, nan, nan, n_c, n_t, "delta method")
    rc, vc = ratio_moments(num_c, den_c)
    rt, vt = ratio_moments(num_t, den_t)
    return _effect(float(rc), float(vc), n_c, float(rt), float(vt), n_t, alpha, "delta method")


def naive_ratio_moments(num: np.ndarray, den: np.ndarray, axis: int = -1) -> tuple[np.ndarray, np.ndarray]:
    """The WRONG variance for a click-through rate: every impression treated as an independent coin.
    Kept only so the demonstrations can show how much it understates the truth."""
    s_num = np.asarray(num, dtype=np.float64).sum(axis=axis)
    s_den = np.asarray(den, dtype=np.float64).sum(axis=axis)
    p = s_num / s_den
    return p, p * (1 - p) / s_den


# ------------------------------------------------------------------ CUPED


@dataclass
class Cuped:
    theta: float
    rho: float  # correlation of the metric with the covariate, pooled over both arms
    variance_ratio: float  # 1 - rho^2: variance of the adjusted estimate relative to the raw one
    effect: Effect

    def to_json(self) -> dict[str, Any]:
        return {"theta": self.theta, "rho": self.rho, "variance_ratio": self.variance_ratio} | {
            "effect": self.effect.to_json()
        }


def cuped_theta(y: np.ndarray, x: np.ndarray, axis: int = -1) -> np.ndarray:
    """theta = cov(Y, X) / var(X). Deng, Xu, Kohavi and Walker (WSDM 2013), equation 4."""
    y, x = np.asarray(y, dtype=np.float64), np.asarray(x, dtype=np.float64)
    xc = x - x.mean(axis=axis, keepdims=True)
    yc = y - y.mean(axis=axis, keepdims=True)
    var_x = (xc * xc).sum(axis=axis)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(var_x > 0, (xc * yc).sum(axis=axis) / var_x, 0.0)


def cuped_adjust(
    y_c: np.ndarray, x_c: np.ndarray, y_t: np.ndarray, x_t: np.ndarray, axis: int = -1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Y - theta (X - mean X), with one theta estimated on both arms pooled (the paper's section
    3.2.2: the same theta must be used in both arms for the difference to stay unbiased). The
    covariate must be measured before the experiment, so the treatment cannot have moved it."""
    y = np.concatenate([np.asarray(y_c, dtype=np.float64), np.asarray(y_t, dtype=np.float64)], axis=axis)
    x = np.concatenate([np.asarray(x_c, dtype=np.float64), np.asarray(x_t, dtype=np.float64)], axis=axis)
    theta = cuped_theta(y, x, axis=axis)
    th = np.expand_dims(theta, axis)
    mx = x.mean(axis=axis, keepdims=True)
    return y_c - th * (x_c - mx), y_t - th * (x_t - mx), theta


def cuped(y_c: np.ndarray, x_c: np.ndarray, y_t: np.ndarray, x_t: np.ndarray, alpha: float = 0.05) -> Cuped:
    """The CUPED-adjusted difference of two means and how much variance the covariate removed."""
    y_c, y_t = np.asarray(y_c, dtype=np.float64), np.asarray(y_t, dtype=np.float64)
    x_c, x_t = np.asarray(x_c, dtype=np.float64), np.asarray(x_t, dtype=np.float64)
    a_c, a_t, theta = cuped_adjust(y_c, x_c, y_t, x_t)
    y, x = np.concatenate([y_c, y_t]), np.concatenate([x_c, x_t])
    rho = float(np.corrcoef(y, x)[0, 1]) if len(y) > 2 and y.std() > 0 and x.std() > 0 else 0.0
    return Cuped(float(theta), rho, 1.0 - rho * rho, welch(a_c, a_t, alpha, method="cuped + welch"))


# ------------------------------------------------------------------ sequential: mixture SPRT


def msprt_log_lambda(diff: Any, var: Any, tau2: float, theta0: float = 0.0) -> np.ndarray:
    """Log of the mixture likelihood ratio against H0: effect = theta0, for an effect estimate `diff`
    whose variance is `var`, with the alternatives mixed over N(theta0, tau2):

        Lambda = sqrt(var / (var + tau2)) * exp(tau2 (diff - theta0)^2 / (2 var (var + tau2)))

    With var = 2 sigma^2 / n this is equation 11 of Johari et al. (KDD 2017); with
    var = (p_c (1 - p_c) + p_t (1 - p_t)) / n it is their equation 12 for binary data. Lambda is 1
    (log 0) where the variance is zero, as in the paper.
    """
    diff = np.asarray(diff, dtype=np.float64)
    var = np.asarray(var, dtype=np.float64)
    ok = np.isfinite(var) & (var > 0) & np.isfinite(diff)
    v = np.where(ok, var, 1.0)
    out = 0.5 * np.log(v / (v + tau2)) + tau2 * (diff - theta0) ** 2 / (2 * v * (v + tau2))
    return np.where(ok, out, 0.0)


def always_valid_p(log_lambda: Any, axis: int = -1) -> np.ndarray:
    """p_n = min(p_{n-1}, 1 / Lambda_n), p_0 = 1 (Johari et al., equation 9). Rejecting when p_n falls
    to alpha or below, at any moment of the experimenter's choosing, has type-I error at most alpha."""
    p = np.minimum(1.0, np.exp(-np.asarray(log_lambda, dtype=np.float64)))
    return np.minimum.accumulate(p, axis=axis)


def msprt_half_width(var: Any, tau2: float, alpha: float = 0.05) -> np.ndarray:
    """Half-width of {theta0 : Lambda(theta0) < 1 / alpha}, the always-valid confidence interval at
    one look. Infinite where the variance is unknown or zero."""
    var = np.asarray(var, dtype=np.float64)
    ok = np.isfinite(var) & (var > 0)
    v = np.where(ok, var, 1.0)
    hw = np.sqrt(2 * v * (v + tau2) / tau2 * (math.log(1 / alpha) + 0.5 * np.log((v + tau2) / v)))
    return np.where(ok, hw, np.inf)


def always_valid_interval(
    diff: Any, var: Any, tau2: float, alpha: float = 0.05, axis: int = -1
) -> tuple[np.ndarray, np.ndarray]:
    """The running intersection of the per-look intervals along `axis`. With probability at least
    1 - alpha the true effect is inside every one of them."""
    diff = np.asarray(diff, dtype=np.float64)
    hw = msprt_half_width(var, tau2, alpha)
    lo = np.where(np.isfinite(hw), diff - hw, -np.inf)
    hi = np.where(np.isfinite(hw), diff + hw, np.inf)
    return np.maximum.accumulate(lo, axis=axis), np.minimum.accumulate(hi, axis=axis)


def mixture_scale(alpha: float = 0.05) -> float:
    """The ratio tau2 / var that makes the always-valid interval narrowest at the look where the
    estimate has variance `var`: the solution of r = 2 log(1 / alpha) + log(1 + r). About 8.2 for
    alpha = 0.05. (Minimising the half-width above over tau2; not a formula from the paper.)"""
    r = 2 * math.log(1 / alpha)
    for _ in range(60):
        r = 2 * math.log(1 / alpha) + math.log1p(r)
    return r


def tau2_for(var_at_plan: float, alpha: float = 0.05) -> float:
    """A mixing variance tuned to the planned end of the experiment: `var_at_plan` is the variance the
    effect estimate is expected to have there. It must be fixed before looking at effect estimates."""
    return mixture_scale(alpha) * float(var_at_plan)


@dataclass
class Sequential:
    p_value: float  # 1 / Lambda at this look, capped at 1: valid at any stopping time
    ci_low: float
    ci_high: float
    tau2: float
    log_lambda: float

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def sequential_look(diff: float, var: float, tau2: float, alpha: float = 0.05) -> Sequential:
    """One look at a running experiment. Because the running minimum of 1 / Lambda is an always-valid
    p-value, 1 / Lambda at the current look is a (conservative) valid one without the history."""
    ll = float(msprt_log_lambda(diff, var, tau2))
    hw = float(msprt_half_width(var, tau2, alpha))
    return Sequential(min(1.0, math.exp(-ll)), diff - hw, diff + hw, tau2, ll)


# ------------------------------------------------------------------ sign test


def sign_test_p(wins_a: Any, wins_b: Any) -> np.ndarray:
    """Exact two-sided binomial test of H0: P(A wins) = 1/2 given the untied comparisons. Vectorised.
    With no untied comparison the p-value is 1."""
    a = np.asarray(wins_a, dtype=np.int64)
    b = np.asarray(wins_b, dtype=np.int64)
    n = a + b
    lo = np.minimum(a, b)
    p = 2 * sps.binom.cdf(lo, np.maximum(n, 1), 0.5)
    return np.where(n > 0, np.minimum(p, 1.0), 1.0)
