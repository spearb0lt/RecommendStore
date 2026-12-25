"""Metrics for probability estimates: AUC, log loss, calibration, and a cluster bootstrap. NumPy only.

Every metric takes optional row weights, which is what makes the bootstrap cheap: a resample is a
vector of integer weights (how often each cluster was drawn), and each metric is one pass over arrays
sorted once. Rows that belong together (the slots of one request, the views of one user) share a
cluster and are resampled together, so the intervals do not pretend those rows are independent.

    auc          probability that a random positive is scored above a random negative; ties count half
    log loss     mean of -[y log p + (1 - y) log(1 - p)], p clipped to [1e-7, 1 - 1e-7]
    ece          expected calibration error over equal-mass bins: sum_b (n_b / n) |mean p_b - mean y_b|.
                 Equal-mass bins, because for a rare event equal-width bins put every row in the first.
"""

from __future__ import annotations

from typing import Any

import numpy as np

EPS = 1e-7


def _weights(n: int, w: np.ndarray | None) -> np.ndarray:
    return np.ones(n, dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)


def row_log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    return -np.where(np.asarray(y) > 0, np.log(p), np.log1p(-p))


def log_loss(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> float:
    w = _weights(len(y), w)
    return float((w * row_log_loss(y, p)).sum() / w.sum())


class _Sorted:
    """A score vector sorted once, with its groups of tied scores, for repeated weighted AUCs."""

    def __init__(self, y: np.ndarray, p: np.ndarray) -> None:
        self.order = np.argsort(p, kind="stable")
        ps = np.asarray(p)[self.order]
        self.pos = (np.asarray(y)[self.order] > 0).astype(np.float64)
        self.starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])

    def auc(self, w: np.ndarray | None = None) -> float:
        ws = np.ones(len(self.order)) if w is None else np.asarray(w, dtype=np.float64)[self.order]
        gp = np.add.reduceat(ws * self.pos, self.starts)
        gn = np.add.reduceat(ws * (1.0 - self.pos), self.starts)
        n_pos, n_neg = gp.sum(), gn.sum()
        if n_pos <= 0 or n_neg <= 0:
            return float("nan")
        below = np.cumsum(gn) - gn
        return float((gp * (below + 0.5 * gn)).sum() / (n_pos * n_neg))


def auc(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> float:
    return _Sorted(y, p).auc(w)


def bin_ids(p: np.ndarray, bins: int = 10) -> np.ndarray:
    """Equal-mass bin of every row, 0 = lowest predictions. Rows with equal predictions share a bin,
    so a constant prediction is one bin."""
    p = np.asarray(p, dtype=np.float64)
    edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, bins + 1)[1:-1]))
    return np.searchsorted(edges, p, side="right")


def ece(
    y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None, bins: int = 10, ids: np.ndarray | None = None
) -> float:
    ids = bin_ids(p, bins) if ids is None else ids
    w = _weights(len(y), w)
    n = int(ids.max()) + 1 if len(ids) else 0
    sp = np.bincount(ids, weights=w * np.asarray(p, dtype=np.float64), minlength=n)
    sy = np.bincount(ids, weights=w * (np.asarray(y) > 0), minlength=n)
    return float(np.abs(sp - sy).sum() / w.sum())


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    """Per equal-mass bin: rows, mean prediction, observed rate and its 95% Wilson interval."""
    y = (np.asarray(y) > 0).astype(np.float64)
    p = np.asarray(p, dtype=np.float64)
    ids = bin_ids(p, bins)
    out = []
    for b in range(int(ids.max()) + 1 if len(ids) else 0):
        m = ids == b
        n = int(m.sum())
        if n == 0:
            continue
        rate = float(y[m].mean())
        z = 1.96
        centre = (rate + z * z / (2 * n)) / (1 + z * z / n)
        half = z * np.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        out.append(
            {
                "bin": b + 1,
                "n": n,
                "predicted": float(p[m].mean()),
                "observed": rate,
                "observed_low": float(max(centre - half, 0.0)),
                "observed_high": float(min(centre + half, 1.0)),
            }
        )
    return out


def _interval(values: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    lo, hi = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def _ci(value: float, draws: np.ndarray) -> dict[str, float]:
    lo, hi = _interval(draws)
    return {"value": float(value), "ci_low": lo, "ci_high": hi}


def evaluate(
    y: np.ndarray,
    preds: dict[str, np.ndarray],
    groups: np.ndarray | None = None,
    reference: str | None = None,
    floor: str | None = None,
    n_boot: int = 300,
    seed: int = 0,
    bins: int = 10,
) -> dict[str, dict[str, Any]]:
    """Metrics of several models on one binary label, with 95% percentile bootstrap intervals.

    All models are scored on the same resamples, so differences between models are paired.

    reference  the model every other model is compared with: `delta_log_loss` and `delta_auc` are
               (model - reference) with their paired intervals
    floor      the model whose log loss is the yardstick for `rel_log_loss` (usually the constant
               base-rate predictor): 1.0 means no better than the floor, lower is better
    groups     cluster id per row (resampled together); None resamples rows

    Per model: auc, log_loss, rel_log_loss, ece, rel_ece (ece / base rate), ratio (mean prediction /
    base rate), each as {value, ci_low, ci_high}, plus the deltas when a reference is given.
    """
    y = (np.asarray(y) > 0).astype(np.float64)
    n = len(y)
    names = list(preds)
    if groups is None:
        groups = np.arange(n)
    _, gid = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = int(gid.max()) + 1 if n else 0
    sorted_ = {m: _Sorted(y, preds[m]) for m in names}
    rows = {m: row_log_loss(y, preds[m]) for m in names}
    ids = {m: bin_ids(preds[m], bins) for m in names}
    p64 = {m: np.asarray(preds[m], dtype=np.float64) for m in names}

    def once(w: np.ndarray | None) -> dict[str, dict[str, float]]:
        ww = _weights(n, w)
        total = ww.sum()
        rate = float((ww * y).sum() / total)
        out = {}
        for m in names:
            ll = float((ww * rows[m]).sum() / total)
            cal = ece(y, p64[m], ww, ids=ids[m])
            out[m] = {
                "auc": sorted_[m].auc(w),
                "log_loss": ll,
                "ece": cal,
                "rel_ece": cal / rate if rate > 0 else float("nan"),
                "ratio": float((ww * p64[m]).sum() / total) / rate if rate > 0 else float("nan"),
            }
        for m in names:
            if floor is not None:
                out[m]["rel_log_loss"] = out[m]["log_loss"] / out[floor]["log_loss"]
            if reference is not None:
                out[m]["delta_log_loss"] = out[m]["log_loss"] - out[reference]["log_loss"]
                out[m]["delta_auc"] = out[m]["auc"] - out[reference]["auc"]
        return out

    point = once(None)
    keys = list(next(iter(point.values()))) if names else []
    draws = {m: {k: np.full(n_boot, np.nan) for k in keys} for m in names}
    rng = np.random.default_rng(seed)
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
        one = once(counts[gid].astype(np.float64))
        for m in names:
            for k in keys:
                draws[m][k][b] = one[m][k]
    return {m: {k: _ci(point[m][k], draws[m][k]) for k in keys} for m in names}


def verdict(delta: dict[str, float], lower_is_better: bool = True) -> str:
    """Reads a paired difference (model - reference): "better", "worse" or "not separated"."""
    lo, hi = delta["ci_low"], delta["ci_high"]
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo <= 0.0 <= hi:
        return "not separated"
    below = hi < 0.0
    return "better" if below == lower_is_better else "worse"
