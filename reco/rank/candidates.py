"""How candidate lists are cut and merged. One set of rules for the engine and for offline scoring.

A retriever contributes the n best items it has evidence for. Lists are merged with weighted
reciprocal rank fusion (Cormack, Clarke & Buettcher, SIGIR 2009): an item's merged score is the sum
over lists of weight / (k + rank), rank counted from 1, with k = 60 as in the paper.
"""

from __future__ import annotations

import numpy as np

RRF_K = 60

# For these families a score of zero (or less) means "no evidence", not "ranked last": an
# item-to-item model has nothing to say about an item no neighbour points to.
NO_EVIDENCE_AT_ZERO = ("item-item", "baseline")


def top_n(scores: np.ndarray, n: int) -> np.ndarray:
    """Indices of the n largest finite scores, best first. Ties break on the lower index."""
    valid = np.flatnonzero(np.isfinite(scores))
    if len(valid) == 0:
        return valid
    if len(valid) > n:
        part = np.argpartition(-scores[valid], n - 1)[:n]
        valid = valid[part]
    return valid[np.lexsort((valid, -scores[valid]))]


def clean(scores: np.ndarray, family: str) -> np.ndarray:
    """A float64 copy of one user's scores with "no evidence" turned into -inf."""
    s = np.asarray(scores).astype(np.float64, copy=True)
    if family in NO_EVIDENCE_AT_ZERO:
        s[s <= 0] = -np.inf
    return s


def top_n_rows(scores: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """`top_n` for every row of a matrix at once: ids [B, n] and scores [B, n], best first.

    Rows with fewer than n finite scores are padded with -inf scores at the end; callers keep the
    finite prefix. The order inside a row is the one `top_n` gives.
    """
    n = min(n, scores.shape[1])
    part = np.argpartition(-scores, n - 1, axis=1)[:, :n]
    vals = np.take_along_axis(scores, part, axis=1)
    order = np.lexsort((part, -vals), axis=1)
    return np.take_along_axis(part, order, axis=1), np.take_along_axis(vals, order, axis=1)


def rrf_merge(lists: list[tuple[float, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Weighted reciprocal rank fusion of ranked id lists. Returns ids best first and their scores."""
    merged: dict[int, float] = {}
    for weight, ids in lists:
        for rank, i in enumerate(ids):
            merged[int(i)] = merged.get(int(i), 0.0) + weight / (RRF_K + rank + 1)
    ids = np.fromiter(merged.keys(), dtype=np.int64, count=len(merged))
    sc = np.fromiter(merged.values(), dtype=np.float64, count=len(merged))
    order = np.lexsort((ids, -sc))
    return ids[order], sc[order]
