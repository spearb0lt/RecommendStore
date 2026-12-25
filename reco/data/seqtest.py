"""Does the order of a user's interactions carry signal? A shuffle test for the interaction log.

Background. Klenitskiy, Volodkevich, Pembek and Vasilev, "Does It Look Sequential? An Analysis of
Datasets for Evaluation of Sequential Recommendations" (RecSys 2024, arXiv:2408.12008) test a
dataset by shuffling the order of each user's interactions, which destroys sequential dependencies
and keeps everything else, and comparing before and after. They use (1) counts of sequential rules
(item 2-grams and 3-grams with support >= 5 and confidence >= 0.1, five shuffles), (2) the relative
change of HitRate@10 / NDCG@10 of SASRec and GRU4Rec when the test input is shuffled, a change above
-10% being read as weak structure, and (3) the overlap of top-10 lists.

What this module does, without training a neural model:

- Rules: the paper's rule counts, on the training period, true order against shuffled order.
- Next-item prediction with a first-order transition model. Transition counts between consecutive
  items are fitted on the TRAINING period. Each VALIDATION-period interaction that has a preceding
  interaction is a prediction task: query = an item from the user's history, target = the item
  actually taken next. The test period is never read.

  Arms:
    true            transitions from the true order; query = the true previous item
    shuffled_input  transitions from the true order; query = a random earlier item of the user
                    (the paper's protocol: fit once, shuffle the test input)
    shuffled_both   transitions from histories shuffled within user; query = a random earlier item
    symmetric       true order with direction removed (counts a->b plus b->a); query = true previous
    popularity      the same top-k for everyone (training popularity), as a floor

  The gap between `true` and the shuffled arms is the signal that order adds on top of "these items
  occur in the same user's history". The gap between `true` and `symmetric` is the signal in the
  direction of a transition alone.

- Uncertainty: users are resampled with replacement (a user's tasks are not independent), giving
  percentile confidence intervals for each hit rate and for the relative change.

Timestamps tie often in review data (several reviews written in one sitting), so ties are broken at
random, never by item index, which would leak the catalog ordering into the "true" order.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import scipy.sparse as sp

from reco import config

DAY_MS = 86_400_000
WEAK_THRESHOLD = -0.10  # the paper's reading: a relative change above -10% is weak structure


def _within_user_order(user: np.ndarray, ts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Chronological order inside each user, with timestamp ties broken at random."""
    return np.lexsort((rng.random(len(user)), ts, user))


def _pairs(user: np.ndarray, item: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Consecutive (a, b) item pairs inside each user, for arrays already grouped by user."""
    same = user[1:] == user[:-1]
    return item[:-1][same], item[1:][same]


def _triples(user: np.ndarray, item: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    same = (user[2:] == user[:-2]) & (user[1:-1] == user[:-2])
    return item[:-2][same], item[1:-1][same], item[2:][same]


def _transition_matrix(a: np.ndarray, b: np.ndarray, n_items: int) -> sp.csr_matrix:
    mat = sp.coo_matrix((np.ones(len(a), dtype=np.float32), (a, b)), shape=(n_items, n_items)).tocsr()
    mat.sum_duplicates()
    return mat


def _topk(mat: sp.csr_matrix, k: int, tiebreak: np.ndarray) -> np.ndarray:
    """Top-k column indices per row by count (ties by `tiebreak`, higher first); -1 pads short rows."""
    n = mat.shape[0]
    out = np.full((n, k), -1, dtype=np.int32)
    indptr, indices, data = mat.indptr, mat.indices, mat.data
    for row in range(n):
        lo, hi = indptr[row], indptr[row + 1]
        if lo == hi:
            continue
        cols = indices[lo:hi]
        score = data[lo:hi].astype(np.float64) + tiebreak[cols]
        if len(cols) > k:
            part = np.argpartition(-score, k - 1)[:k]
            cols, score = cols[part], score[part]
        order = np.argsort(-score, kind="stable")
        out[row, : len(order)] = cols[order]
    return out


def _hits(topk: np.ndarray, query: np.ndarray, target: np.ndarray) -> np.ndarray:
    """1.0 where the target is among the query's top-k successors."""
    return (topk[query] == target[:, None]).any(axis=1).astype(np.float64)


def _rule_counts(
    user: np.ndarray, item: np.ndarray, n_items: int, min_support: int, min_confidence: float
) -> tuple[int, int]:
    """Number of 2-gram and 3-gram rules passing the support and confidence thresholds."""
    a, b = _pairs(user, item)
    key2 = a.astype(np.int64) * n_items + b
    uniq2, cnt2 = np.unique(key2, return_counts=True)
    prefix1 = np.bincount(a, minlength=n_items)
    conf2 = cnt2 / prefix1[uniq2 // n_items]
    rules2 = int(((cnt2 >= min_support) & (conf2 >= min_confidence)).sum())
    x, y, z = _triples(user, item)
    key_xy = x.astype(np.int64) * n_items + y
    key3 = key_xy * n_items + z
    uniq3, cnt3 = np.unique(key3, return_counts=True)
    uniq_xy, cnt_xy = np.unique(key_xy, return_counts=True)
    conf3 = cnt3 / cnt_xy[np.searchsorted(uniq_xy, uniq3 // n_items)]
    rules3 = int(((cnt3 >= min_support) & (conf3 >= min_confidence)).sum())
    return rules2, rules3


def _ci(samples: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def sequential_structure_test(
    user: np.ndarray,
    item: np.ndarray,
    ts: np.ndarray,
    split: np.ndarray,
    n_items: int,
    k: int = 10,
    n_shuffles: int = 5,
    n_boot: int = 1000,
    min_support: int = 5,
    min_confidence: float = 0.1,
    seed: int = 0,
) -> dict[str, Any]:
    """Run the shuffle test. `split` uses 0 = train, 1 = validation; other codes are ignored."""
    rng = np.random.default_rng(seed)
    keep = split <= 1
    user, item, ts, split = user[keep], item[keep].astype(np.int64), ts[keep], split[keep]
    order = _within_user_order(user, ts, rng)
    user, item, ts, split = user[order], item[order], ts[order], split[order]
    n = len(user)

    # training sequences are a time prefix of each user's history
    tr = split == 0
    u_tr, i_tr = user[tr], item[tr]
    popularity = np.bincount(i_tr, minlength=n_items).astype(np.float64)
    tiebreak = popularity / (popularity.max() + 1.0) * 0.5  # below one count: only breaks ties

    a, b = _pairs(u_tr, i_tr)
    mat_true = _transition_matrix(a, b, n_items)
    topk_true = _topk(mat_true, k, tiebreak)
    topk_sym = _topk((mat_true + mat_true.T).tocsr(), k, tiebreak)
    top_pop = np.argsort(-popularity, kind="stable")[:k]

    # prediction tasks: validation interactions with a predecessor
    pos = np.flatnonzero((split == 1) & (np.arange(n) > 0))
    pos = pos[user[pos] == user[pos - 1]]
    if len(pos) == 0:
        raise ValueError("no validation interaction has a predecessor; nothing to test")
    first = np.zeros(n, dtype=np.int64)  # index of the first event of the user owning each position
    starts = np.flatnonzero(np.r_[True, user[1:] != user[:-1]])
    first[starts] = starts
    first = np.maximum.accumulate(first)
    target = item[pos]
    query_true = item[pos - 1]
    task_user = user[pos]
    same_day = (ts[pos] // DAY_MS) == (ts[pos - 1] // DAY_MS)

    hits: dict[str, np.ndarray] = {
        "true": _hits(topk_true, query_true, target),
        "symmetric": _hits(topk_sym, query_true, target),
        "popularity": np.isin(target, top_pop).astype(np.float64),
    }
    shuf_input = np.zeros(len(pos))
    shuf_both = np.zeros(len(pos))
    per_seed_input, per_seed_both = [], []
    rules_true = _rule_counts(u_tr, i_tr, n_items, min_support, min_confidence)
    rules_shuffled: list[tuple[int, int]] = []
    for _ in range(n_shuffles):
        span = pos - first[pos]  # number of earlier events of the same user (>= 1)
        query_rand = item[first[pos] + np.floor(rng.random(len(pos)) * span).astype(np.int64)]
        h_in = _hits(topk_true, query_rand, target)
        perm = np.lexsort((rng.random(len(u_tr)), u_tr))  # shuffle inside each user's training history
        i_shuf = i_tr[perm]
        sa, sb = _pairs(u_tr, i_shuf)  # u_tr is sorted, so the permutation keeps users grouped
        h_both = _hits(_topk(_transition_matrix(sa, sb, n_items), k, tiebreak), query_rand, target)
        rules_shuffled.append(_rule_counts(u_tr, i_shuf, n_items, min_support, min_confidence))
        shuf_input += h_in
        shuf_both += h_both
        per_seed_input.append(float(h_in.mean()))
        per_seed_both.append(float(h_both.mean()))
    hits["shuffled_input"] = shuf_input / n_shuffles
    hits["shuffled_both"] = shuf_both / n_shuffles

    # user-level bootstrap
    users_u, inv = np.unique(task_user, return_inverse=True)
    n_users = len(users_u)
    per_user_n = np.bincount(inv, minlength=n_users).astype(np.float64)
    per_user = {name: np.bincount(inv, weights=h, minlength=n_users) for name, h in hits.items()}
    boot = {name: np.empty(n_boot) for name in hits}
    for r in range(n_boot):
        idx = rng.integers(0, n_users, n_users)
        denom = per_user_n[idx].sum()
        for name, sums in per_user.items():
            boot[name][r] = sums[idx].sum() / denom

    def arm(name: str) -> dict[str, float]:
        lo, hi = _ci(boot[name])
        return {"value": float(hits[name].mean()), "ci_low": lo, "ci_high": hi}

    def change(name: str) -> dict[str, float | None]:
        base = float(hits["true"].mean())
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = boot[name] / boot["true"] - 1.0
        rel = rel[np.isfinite(rel)]
        if base == 0.0 or len(rel) == 0:  # the true-order arm never hits: a relative change is undefined
            return {"value": None, "ci_low": None, "ci_high": None}
        lo, hi = _ci(rel)
        return {"value": float(hits[name].mean() / base - 1.0), "ci_low": lo, "ci_high": hi}

    def subset(mask: np.ndarray) -> dict[str, Any]:
        m = int(mask.sum())
        return {
            "tasks": m,
            "true": float(hits["true"][mask].mean()) if m else None,
            "shuffled_input": float(hits["shuffled_input"][mask].mean()) if m else None,
            "shuffled_both": float(hits["shuffled_both"][mask].mean()) if m else None,
        }

    tied = ts[1:][user[1:] == user[:-1]] == ts[:-1][user[1:] == user[:-1]]
    r2 = float(np.mean([r[0] for r in rules_shuffled]))
    r3 = float(np.mean([r[1] for r in rules_shuffled]))
    rel_input = change("shuffled_input")
    result: dict[str, Any] = {
        "method": "first-order transition model, shuffle within user; fitted on train, scored on validation",
        "reference": "Klenitskiy et al., RecSys 2024, arXiv:2408.12008",
        "k": k,
        "n_shuffles": n_shuffles,
        "n_bootstrap": n_boot,
        "seed": seed,
        "train_transitions": len(a),
        "distinct_train_transitions": int(mat_true.nnz),
        "tasks": len(pos),
        "task_users": n_users,
        "adjacent_pairs_with_identical_timestamp": float(tied.mean()) if len(tied) else 0.0,
        "tasks_same_day_as_previous": float(same_day.mean()),
        "queries_with_any_successor": float((topk_true[query_true, 0] >= 0).mean()),
        "hit_rate": {
            name: arm(name) for name in ("true", "shuffled_input", "shuffled_both", "symmetric", "popularity")
        },
        "relative_change_vs_true": {
            name: change(name) for name in ("shuffled_input", "shuffled_both", "symmetric")
        },
        "shuffle_seed_spread": {
            "shuffled_input": {"min": min(per_seed_input), "max": max(per_seed_input)},
            "shuffled_both": {"min": min(per_seed_both), "max": max(per_seed_both)},
        },
        "by_gap": {"same_day": subset(same_day), "later_day": subset(~same_day)},
        "rules": {
            "min_support": min_support,
            "min_confidence": min_confidence,
            "bigrams_true": rules_true[0],
            "bigrams_shuffled_mean": r2,
            "bigrams_relative_change": r2 / rules_true[0] - 1.0 if rules_true[0] else None,
            "trigrams_true": rules_true[1],
            "trigrams_shuffled_mean": r3,
            "trigrams_relative_change": r3 / rules_true[1] - 1.0 if rules_true[1] else None,
        },
        "weak_threshold": WEAK_THRESHOLD,
    }
    # sequential structure is present if even the upper end of the interval is a drop beyond -10%
    if rel_input["value"] is None:
        result["verdict"] = "inconclusive"
    else:
        result["verdict"] = (
            "sequential"
            if rel_input["ci_high"] < WEAK_THRESHOLD
            else "weak"
            if rel_input["ci_low"] > WEAK_THRESHOLD
            else "inconclusive"
        )
    return result


def run(root: Path | None = None, **kwargs: Any) -> dict[str, Any]:
    """Run the test on the processed interaction log."""
    root = Path(root or config.PROCESSED)
    inter = pl.read_parquet(root / "interactions.parquet", columns=["user_idx", "item_idx", "ts", "split"])
    n_items = int(pl.scan_parquet(root / "items.parquet").select(pl.len()).collect().item())
    return sequential_structure_test(
        inter["user_idx"].to_numpy(),
        inter["item_idx"].to_numpy(),
        inter["ts"].to_numpy(),
        inter["split"].to_numpy(),
        n_items=n_items,
        **kwargs,
    )
