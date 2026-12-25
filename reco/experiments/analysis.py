"""Analysis of one experiment from per-visitor aggregates of the event log.

The visitor is the unit of randomisation, so the visitor is the unit of analysis. The caller (the API
service, which owns the database) collapses the event log to one row per exposed visitor; this
module turns those rows into exposure counts, the sample-ratio check and a metric table. It knows
nothing about the database, which keeps it testable on arrays.

Every metric gets two readings: the ordinary fixed-horizon interval and p-value, valid only if the
experiment is read once at a size planned in advance, and the always-valid ones (mixture SPRT),
valid however often the page is opened. A dashboard is looked at repeatedly, so the always-valid
reading is the one to act on.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from reco.experiments import ILLUSTRATIVE_LABEL
from reco.experiments import stats as st
from reco.experiments.config import GUARDRAILS, HOLDOUT, INTERLEAVED, METRICS, Experiment
from reco.experiments.interleaving import interleaving_test

# name -> (label, kind, numerator column, denominator column or None, lower is better?)
METRIC_INFO: dict[str, tuple[str, str, str, str | None, bool]] = {
    "ctr": ("Click-through rate (clicks per impression)", "ratio", "clicks", "impressions", False),
    "clicks_per_user": ("Clicks per visitor", "mean", "clicks", None, False),
    "clickers": ("Visitors who clicked", "mean", "clicked", None, False),
    "atc_rate": ("Adds to cart per impression", "ratio", "add_to_cart", "impressions", False),
    "conversion": ("Visitors who bought", "mean", "bought", None, False),
    "revenue_per_user": ("Attributed revenue per visitor (USD)", "mean", "revenue", None, False),
    "latency_ms": ("Latency per request (ms)", "ratio", "latency_ms", "impressions", True),
    "fallback_rate": ("Requests that needed the fallback policy", "ratio", "fallbacks", "impressions", True),
}
COLUMNS = (
    "impressions",
    "clicks",
    "add_to_cart",
    "purchases",
    "revenue",
    "latency_ms",
    "fallbacks",
    "pre_clicks",
)


@dataclass
class Units:
    """One row per exposed visitor. `variant` is the logged variant name; the numeric columns are that
    visitor's totals inside the experiment, and `pre_clicks` their clicks before first exposure."""

    variant: np.ndarray
    impressions: np.ndarray
    clicks: np.ndarray
    add_to_cart: np.ndarray
    purchases: np.ndarray
    revenue: np.ndarray
    latency_ms: np.ndarray
    fallbacks: np.ndarray
    pre_clicks: np.ndarray

    @classmethod
    def from_rows(cls, rows: list[dict[str, Any]]) -> Units:
        return cls(
            variant=np.asarray([r["variant"] for r in rows], dtype=object),
            **{c: np.asarray([float(r.get(c, 0.0) or 0.0) for r in rows], dtype=np.float64) for c in COLUMNS},
        )

    def __len__(self) -> int:
        return len(self.variant)

    def column(self, name: str, mask: np.ndarray) -> np.ndarray:
        if name == "clicked":
            return (self.clicks[mask] > 0).astype(np.float64)
        if name == "bought":
            return (self.purchases[mask] > 0).astype(np.float64)
        return getattr(self, name)[mask]


def exposures(exp: Experiment, variant: np.ndarray) -> tuple[list[dict[str, Any]], st.SrmResult]:
    """Exposure counts per logged variant against the configured shares, and the sample-ratio check."""
    expected = exp.expected_shares
    names = list(expected)
    counts = [int((variant == name).sum()) for name in names]
    total = sum(counts)
    rows = [
        {
            "variant": name,
            "policy": (exp.variant(name).policy if exp.variant(name) else None),
            "exposures": c,
            "expected_share": expected[name],
            "observed_share": c / total if total else None,
        }
        for name, c in zip(names, counts, strict=True)
    ]
    return rows, st.srm_check(counts, [expected[n] for n in names])


def _metric_row(
    exp: Experiment,
    name: str,
    role: str,
    units: Units,
    c_mask: np.ndarray,
    t_mask: np.ndarray,
    treatment: str,
    alpha: float,
) -> dict[str, Any]:
    label, kind, num, den, lower_better = METRIC_INFO[name]
    n_c, n_t = int(c_mask.sum()), int(t_mask.sum())
    if kind == "ratio":
        eff = st.ratio_test(
            units.column(num, c_mask), units.column(den, c_mask), units.column(num, t_mask), units.column(den, t_mask), alpha
        )  # fmt: skip
    else:
        eff = st.welch(units.column(num, c_mask), units.column(num, t_mask), alpha)
    row: dict[str, Any] = {
        "metric": name,
        "label": label,
        "role": role,
        "lower_is_better": lower_better,
    } | eff.to_json()
    row |= {"av_p_value": None, "av_ci_low": None, "av_ci_high": None, "needed_per_arm": None}
    if math.isfinite(eff.se) and eff.se > 0 and n_c > 1 and n_t > 1:
        # variance of each arm's estimate is (per-visitor variance) / n; project both to the planned size
        shares = exp.shares
        s_c, s_t = shares[exp.variants[0].name], shares[treatment]
        var_c, var_t = _arm_variances(kind, units, num, den, c_mask, t_mask)
        planned = max(exp.planned_units * (1.0 - exp.holdout), 2.0)
        tau2 = st.tau2_for(var_c * n_c / (planned * s_c) + var_t * n_t / (planned * s_t), alpha)
        seq = st.sequential_look(eff.diff, eff.se**2, tau2, alpha)
        row |= {"av_p_value": seq.p_value, "av_ci_low": seq.ci_low, "av_ci_high": seq.ci_high}
        if eff.control and math.isfinite(eff.control):
            sd = math.sqrt((var_c * n_c + var_t * n_t) / 2)
            row["needed_per_arm"] = st.sample_size_mean(sd, 0.10 * abs(eff.control), alpha, 0.8)
    return _finite(row)


def _arm_variances(
    kind: str, units: Units, num: str, den: str | None, c_mask: np.ndarray, t_mask: np.ndarray
) -> tuple[float, float]:
    """Variance of each arm's estimate."""
    if kind == "ratio" and den is not None:
        return (
            float(st.ratio_moments(units.column(num, c_mask), units.column(den, c_mask))[1]),
            float(st.ratio_moments(units.column(num, t_mask), units.column(den, t_mask))[1]),
        )
    return float(st.moments(units.column(num, c_mask))[1]), float(st.moments(units.column(num, t_mask))[1])


def _finite(row: dict[str, Any]) -> dict[str, Any]:
    return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in row.items()}


def analyze(exp: Experiment, units: Units, alpha: float = 0.05, simulated: bool = False) -> dict[str, Any]:
    """Exposure counts, sample-ratio check and the metric table of an A/B experiment. The first
    variant is the control; every other variant is compared with it. Held-out visitors are counted
    in the exposure table and take no part in the comparison."""
    exposure_rows, srm = exposures(exp, units.variant)
    out: dict[str, Any] = {
        "experiment": exp.to_json(),
        "units": len(units),
        "exposures": exposure_rows,
        "srm": srm.to_json(),
        "alpha": alpha,
        "comparisons": [],
        "interleaving": None,
        "warnings": [],
        "illustrative": not simulated,
        "caveat": "Simulated visitors." if simulated else ILLUSTRATIVE_LABEL,
    }
    if srm.mismatch:
        out["warnings"].append(
            "Sample-ratio mismatch: the exposure counts do not fit the configured split. Do not read the "
            "metrics until the cause is found."
        )
    if exp.interleave:
        return out
    control = exp.variants[0]
    c_mask = units.variant == control.name
    names = [exp.primary_metric] + [m for m in METRICS if m != exp.primary_metric]
    for treatment in exp.variants[1:]:
        t_mask = units.variant == treatment.name
        roles = [(m, "primary" if m == exp.primary_metric else "secondary") for m in names]
        roles += [(g, "guardrail") for g in exp.guardrails if g in GUARDRAILS]
        rows = [_metric_row(exp, m, role, units, c_mask, t_mask, treatment.name, alpha) for m, role in roles]
        cuped = None
        if c_mask.sum() > 2 and t_mask.sum() > 2 and float(units.pre_clicks[c_mask | t_mask].var()) > 0:
            res = st.cuped(
                units.clicks[c_mask],
                units.pre_clicks[c_mask],
                units.clicks[t_mask],
                units.pre_clicks[t_mask],
                alpha,
            )
            cuped = _finite({
                "metric": "clicks_per_user", "covariate": "clicks before first exposure", "theta": res.theta, "rho": res.rho,
                "variance_ratio": res.variance_ratio, **{k: v for k, v in res.effect.to_json().items() if k != "method"},
            })  # fmt: skip
        out["comparisons"].append({
            "control": control.name, "treatment": treatment.name, "n_control": int(c_mask.sum()),
            "n_treatment": int(t_mask.sum()), "metrics": rows, "cuped": cuped,
        })  # fmt: skip
    return out


def analyze_interleaving(
    exp: Experiment,
    variant: np.ndarray,
    h_a: np.ndarray,
    h_b: np.ndarray,
    visitor: np.ndarray,
    alpha: float = 0.05,
    simulated: bool = False,
) -> dict[str, Any]:
    """An interleaving experiment: `variant` per exposed visitor (for the exposure table), and per
    interleaved impression the credited clicks of each team with the visitor it belongs to. Team A
    is the first variant (the control), team B the second."""
    out = analyze(exp, Units.from_rows([{"variant": v} for v in variant]), alpha, simulated)
    result = interleaving_test(h_a, h_b, visitor, alpha)
    a, b = exp.variants[0], exp.variants[1]
    out["interleaving"] = result.to_json() | {
        "a": {"variant": a.name, "policy": a.policy},
        "b": {"variant": b.name, "policy": b.policy},
        "impressions": len(h_a),
        "preferred": None if result.winner is None else (b.name if result.winner == "b" else a.name),
    }
    return out


__all__ = ["HOLDOUT", "INTERLEAVED", "METRIC_INFO", "Units", "analyze", "analyze_interleaving", "exposures"]
