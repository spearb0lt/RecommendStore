"""Ranking metrics, written as small pure functions so they can be checked by hand.

Conventions (stated because libraries differ; see Tamm et al., arXiv:2206.12858):

  hits         boolean [n_users, K]; hits[u, r] is True when the item at rank r (0-based) is relevant
  n_relevant   number of relevant items for each user (all of them, not only those in the top K)

  recall@k     hits in top k / n_relevant
  precision@k  hits in top k / k
  hitrate@k    1 if any hit in top k
  mrr@k        1 / rank of the first hit in top k (rank is 1-based), else 0
  ndcg@k       DCG@k / IDCG@k, binary gains, log2 discount, IDCG uses min(n_relevant, k) ideal hits

Every function returns one value per user. Averages and confidence intervals are taken by callers.
"""

from __future__ import annotations

import numpy as np


def recall_at_k(hits: np.ndarray, n_relevant: np.ndarray, k: int) -> np.ndarray:
    return hits[:, :k].sum(axis=1) / np.maximum(n_relevant, 1)


def precision_at_k(hits: np.ndarray, k: int) -> np.ndarray:
    return hits[:, :k].sum(axis=1) / float(k)


def hitrate_at_k(hits: np.ndarray, k: int) -> np.ndarray:
    return hits[:, :k].any(axis=1).astype(np.float64)


def mrr_at_k(hits: np.ndarray, k: int) -> np.ndarray:
    h = hits[:, :k]
    first = h.argmax(axis=1)
    return np.where(h.any(axis=1), 1.0 / (first + 1.0), 0.0)


def ndcg_at_k(hits: np.ndarray, n_relevant: np.ndarray, k: int) -> np.ndarray:
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (hits[:, :k] * discounts[None, : hits[:, :k].shape[1]]).sum(axis=1)
    ideal_counts = np.minimum(n_relevant, k).astype(np.int64)
    cum = np.concatenate(([0.0], np.cumsum(discounts)))
    idcg = cum[ideal_counts]
    return np.where(idcg > 0, dcg / np.maximum(idcg, 1e-12), 0.0)


def intra_list_diversity(top_categories: np.ndarray) -> np.ndarray:
    """Share of item pairs in each list that come from different categories. [n_users, K] -> [n_users]."""
    n, k = top_categories.shape
    if k < 2:
        return np.zeros(n)
    sorted_cats = np.sort(top_categories, axis=1)
    # count same-category pairs from run lengths
    same_pairs = np.zeros(n, dtype=np.float64)
    run = np.ones(n, dtype=np.float64)
    for col in range(1, k):
        same = sorted_cats[:, col] == sorted_cats[:, col - 1]
        same_pairs += np.where(same, run, 0.0)
        run = np.where(same, run + 1.0, 1.0)
    total_pairs = k * (k - 1) / 2.0
    return 1.0 - same_pairs / total_pairs


def novelty(top_items: np.ndarray, item_pop: np.ndarray, n_users: int) -> np.ndarray:
    """Mean self-information of the recommended items: -log2(share of users who interacted)."""
    p = (item_pop[top_items] + 1.0) / (n_users + 1.0)
    return (-np.log2(p)).mean(axis=1)


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 300, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Mean with a percentile bootstrap confidence interval over users."""
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(values.mean())
    if n == 1 or n_boot <= 0:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        means[b] = values[rng.integers(0, n, n)].mean()
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return mean, float(lo), float(hi)
