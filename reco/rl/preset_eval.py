"""What a trained preset does, measured three ways. NumPy only; scores come from the serving model.

1. Next-item accuracy on held-out logged interactions: hit rate and NDCG at K, reported separately
   for the clicks that ended in a purchase and the clicks that did not (the split of Xin et al. 2020).
   Ranking is over the whole catalog, no sampled negatives.
2. What the lists look like (guardrails): catalog coverage, intra-list diversity by level-1 category,
   mean popularity rank (1 = the most popular item), share of the list taken by the 10% most popular
   items, mean price.
3. What the policy is worth in the simulator (SIMULATED): clicks, purchases, revenue and length of
   whole sessions when the model ranks the candidate pool behind the store's exploration layer.

Measurement 3 is the only one that is a statement about outcomes; 1 and 2 describe the lists. None of
them uses a Q-head or any other part of the trained model as the judge.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from reco.eval.metrics import intra_list_diversity
from reco.models.base import HistoryBatch, Recommender
from reco.rl.sessions import InteractionLog
from reco.sim.world import PublicItems

ScoreFn = Callable[[np.ndarray], np.ndarray]
KS = (5, 10, 20)


def serving_score_fn(model: Recommender, max_len: int | None = None) -> ScoreFn:
    """Scores from the serving implementation for states given as [B, L] item ids with -1 padding."""

    def fn(states: np.ndarray) -> np.ndarray:
        rows = [row[row >= 0].astype(np.int32) for row in np.asarray(states)]
        if max_len is not None:
            rows = [r[-max_len:] for r in rows]
        return model.score(HistoryBatch(items=rows))

    return fn


def encoder_score_fn(model: Any) -> ScoreFn:
    """Scores of a `SequenceEncoderModel` without its empty-history rule.

    The serving class returns zeros for an empty history so the pipeline can fall back. The protocol
    of Xin et al. scores the first event of a session too, from an all-padding state; this function
    runs the same exported encoder and item matrix for that case.
    """
    max_len = int(model.params["max_len"])

    def fn(states: np.ndarray) -> np.ndarray:
        states = np.asarray(states)
        seq = np.zeros((len(states), max_len), dtype=np.int64)
        take = min(max_len, states.shape[1])
        seq[:, max_len - take :] = states[:, states.shape[1] - take :].astype(np.int64) + 1
        user = model._ensure().run(["user"], {"seq": seq})[0].astype(np.float32)
        scores = user @ model.item_emb.T
        return scores if model.item_bias is None else scores + model.item_bias[None, :]

    return fn


def target_ranks(
    score_fn: ScoreFn, states: np.ndarray, targets: np.ndarray, exclude_seen: bool = True, batch: int = 512
) -> np.ndarray:
    """Rank of each target in the full-catalog ranking (0 = first). Ties count against the target."""
    ranks = np.empty(len(targets), dtype=np.int64)
    for start in range(0, len(targets), batch):
        sl = slice(start, start + batch)
        scores = np.asarray(score_fn(states[sl]), dtype=np.float32)
        st = np.asarray(states[sl])
        rows = np.arange(len(st))
        target_score = scores[rows, targets[sl]].copy()
        if exclude_seen:
            r, c = np.nonzero(st >= 0)
            scores[r, st[r, c]] = -np.inf
            scores[rows, targets[sl]] = target_score
        ranks[sl] = (scores >= target_score[:, None]).sum(axis=1) - 1
    return ranks


def hit_and_ndcg(ranks: np.ndarray, ks: tuple[int, ...] = KS) -> dict[str, float]:
    out: dict[str, float] = {"n": float(len(ranks))}
    for k in ks:
        hit = ranks < k
        out[f"hr@{k}"] = float(hit.mean()) if len(ranks) else float("nan")
        out[f"ndcg@{k}"] = float((hit / np.log2(ranks + 2.0)).mean()) if len(ranks) else float("nan")
    return out


def next_item_metrics(
    score_fn: ScoreFn, log: InteractionLog, ks: tuple[int, ...] = KS, exclude_seen: bool = True
) -> dict[str, dict[str, float]]:
    """Hit rate and NDCG of the logged next item, for purchases, for clicks without a purchase, and overall."""
    ranks = target_ranks(score_fn, log.state, log.item.astype(np.int64), exclude_seen)
    return {
        "purchase": hit_and_ndcg(ranks[log.purchase], ks),
        "click": hit_and_ndcg(ranks[~log.purchase], ks),
        "all": hit_and_ndcg(ranks, ks),
    }


def top_lists(score_fn: ScoreFn, states: np.ndarray, k: int = 10, batch: int = 512) -> np.ndarray:
    """The top-K list for each state, items already in the state excluded. [n, K] item ids."""
    out = np.empty((len(states), k), dtype=np.int64)
    for start in range(0, len(states), batch):
        st = np.asarray(states[start : start + batch])
        scores = np.asarray(score_fn(st), dtype=np.float32).copy()
        r, c = np.nonzero(st >= 0)
        scores[r, st[r, c]] = -np.inf
        part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1, kind="stable")
        out[start : start + len(st)] = np.take_along_axis(part, order, axis=1)
    return out


def list_metrics(lists: np.ndarray, items: PublicItems) -> dict[str, float]:
    """Guardrail metrics of a set of top-K lists."""
    n_items = items.n_items
    pop_rank = np.empty(n_items, dtype=np.int64)
    pop_rank[np.argsort(-items.pop, kind="stable")] = np.arange(1, n_items + 1)
    head = pop_rank <= max(round(0.1 * n_items), 1)
    counts = np.bincount(lists.ravel(), minlength=n_items).astype(np.float64)
    share = np.sort(counts) / max(counts.sum(), 1.0)
    gini = float(1.0 - 2.0 * np.sum(np.cumsum(share)) / n_items + 1.0 / n_items)
    return {
        "coverage": float((counts > 0).mean()),
        "diversity": float(intra_list_diversity(items.cat_l1[lists]).mean()),
        "popularity_rank": float(pop_rank[lists].mean()),
        "head_share": float(head[lists].mean()),
        "price": float(items.price[lists].mean()),
        "exposure_gini": gini,
        "k": float(lists.shape[1]),
        "n_lists": float(len(lists)),
    }


def list_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Mean share of items two sets of top-K lists have in common, list by list."""
    same = (a[:, :, None] == b[:, None, :]).any(axis=2)
    return float(same.mean())
