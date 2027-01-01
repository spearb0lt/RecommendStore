"""The offline evaluator.

Protocol (PLAN.md section 9.1):
  * one global time cut; a user's history is everything before the cut, the targets are everything
    they interacted with in the evaluated period
  * the model ranks the FULL catalog; items already in the history are excluded; no sampled negatives
  * metrics are averaged over users and reported with bootstrap confidence intervals
  * the same `model.score()` that serves production requests is what gets evaluated

Evaluating `split=VAL` uses histories from TRAIN and expects the model to be fitted with upto=TRAIN.
Evaluating `split=TEST` uses histories from TRAIN+VAL and expects the model fitted with upto=VAL.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from reco.data.store import TEST, VAL, Dataset
from reco.eval import metrics as M
from reco.models.base import HistoryBatch, Recommender


@dataclass
class EvalConfig:
    split: int = VAL
    ks: tuple[int, ...] = (10, 20, 50)
    batch_size: int = 1024
    max_history: int = 200
    max_users: int | None = None  # subsample evaluation users (fixed seed) to bound run time
    users: np.ndarray | None = None  # score only these users (a model that held some users out)
    n_boot: int = 300
    seed: int = 0
    exclude_seen: bool = True
    popular_top_n: int = 100  # hits outside the N most popular items count as "serendipitous"
    # A study may change the histories the model is shown (`reco.eval.seqshuffle` shuffles them).
    # What is excluded as already seen and what counts as a hit do not change with it.
    history_transform: Callable[[HistoryBatch], HistoryBatch] | None = None


@dataclass
class EvalResult:
    model: str
    family: str
    split: str
    n_users: int
    n_cold_users: int
    metrics: dict[str, dict[str, float]]  # name -> {value, ci_low, ci_high}
    slices: dict[str, dict[str, dict[str, float]]]
    seconds: float
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "family": self.family,
            "split": self.split,
            "n_users": self.n_users,
            "n_cold_users": self.n_cold_users,
            "metrics": self.metrics,
            "slices": self.slices,
            "seconds": round(self.seconds, 2),
            "extra": self.extra,
        }


_TIE_KEYS: dict[int, np.ndarray] = {}


def tie_keys(n: int) -> np.ndarray:
    """A fixed pseudo-random key per item index (SplitMix64 of the index, all keys distinct).

    Equal scores are ordered by this key. It is arithmetic on integers, so it is the same on every
    machine and NumPy version, and it is unrelated to the item index, which in this catalog runs
    from the most to the least popular item of each department.
    """
    keys = _TIE_KEYS.get(n)
    if keys is None:
        with np.errstate(over="ignore"):
            z = np.arange(n, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            keys = z ^ (z >> np.uint64(31))
        _TIE_KEYS[n] = keys
    return keys


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores per row, best first; equal scores in the order of `tie_keys`.

    `argpartition` alone is not enough: when the k-th score is shared with items it left out, which
    of them it returns depends on the NumPy build and the CPU (measured 2027-01-01: a model whose
    scores tie by the thousand scored NDCG@10 0.0031 on one machine and 0.0021 on another). Rows
    with such a tie at the cut are completed here from all tied items by key.
    """
    n = scores.shape[1]
    k = min(k, n)
    keys = tie_keys(n)
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(scores, part, axis=1)
    kth = part_scores.min(axis=1, keepdims=True)
    tied_inside = (part_scores == kth).sum(axis=1)
    tied_in_all = (scores == kth).sum(axis=1)
    for row in np.flatnonzero(tied_in_all > tied_inside):
        tied = np.flatnonzero(scores[row] == kth[row, 0])
        chosen = tied[np.argsort(keys[tied], kind="stable")[: tied_inside[row]]]
        part[row] = np.concatenate([part[row][part_scores[row] > kth[row, 0]], chosen])
    part_scores = np.take_along_axis(scores, part, axis=1)
    order = np.lexsort((keys[part], -part_scores), axis=1)
    return np.take_along_axis(part, order, axis=1)


def _popularity_groups(counts: np.ndarray) -> np.ndarray:
    """0 = head, 1 = torso, 2 = tail: each group holds about a third of all interactions. 3 = cold."""
    order = np.argsort(-counts, kind="stable")
    cum = np.cumsum(counts[order]) / max(counts.sum(), 1)
    group_sorted = np.where(cum <= 1 / 3, 0, np.where(cum <= 2 / 3, 1, 2))
    groups = np.empty(len(counts), dtype=np.int8)
    groups[order] = group_sorted
    groups[counts == 0] = 3
    return groups


def rank_users(
    model: Recommender, ds: Dataset, hist, users: np.ndarray, k: int, cfg: EvalConfig
) -> np.ndarray:
    """Top-k item indices for each user, best first, with the user's full history excluded."""
    upto = cfg.split - 1
    out = np.empty((len(users), k), dtype=np.int32)
    for start in range(0, len(users), cfg.batch_size):
        chunk = users[start : start + cfg.batch_size]
        batch = HistoryBatch.from_histories(hist, chunk, max_len=cfg.max_history, now_ms=ds.cut_ts(upto))
        if cfg.history_transform is not None:
            batch = cfg.history_transform(batch)
        scores = model.score(batch)
        if scores.shape != (len(chunk), ds.n_items):
            raise ValueError(
                f"{model.name}.score returned {scores.shape}, expected {(len(chunk), ds.n_items)}"
            )
        if cfg.exclude_seen:
            scores = np.array(scores, dtype=np.float32, copy=True)
            for row, u in enumerate(chunk):  # the FULL history is excluded, not only the truncated part
                scores[row, hist.of(u)] = -np.inf
        out[start : start + len(chunk)] = top_k(scores, k)
    return out


def evaluation_users(n_targets: np.ndarray, hist_len: np.ndarray, cfg: EvalConfig) -> np.ndarray:
    """
    The users a run scores, in ascending order: those with a target in the split and a history
    before it, narrowed to `cfg.users` and subsampled to `cfg.max_users` with the run's seed.
    """
    users = np.flatnonzero((n_targets > 0) & (hist_len > 0))
    if cfg.users is not None:
        users = np.intersect1d(users, np.asarray(cfg.users, dtype=np.int64))
    if cfg.max_users is not None and len(users) > cfg.max_users:
        users = np.sort(np.random.default_rng(cfg.seed).choice(users, cfg.max_users, replace=False))
    return users


def evaluate(model: Recommender, ds: Dataset, cfg: EvalConfig | None = None) -> EvalResult:
    cfg = cfg or EvalConfig()
    t0 = time.time()
    upto = cfg.split - 1
    hist = ds.histories(upto)
    targets = ds.targets(cfg.split)
    n_targets_all = np.asarray(targets.sum(axis=1)).ravel().astype(np.int64)
    hist_len_all = hist.lengths()

    warm = evaluation_users(n_targets_all, hist_len_all, cfg)
    n_cold_users = int(((n_targets_all > 0) & (hist_len_all == 0)).sum())

    kmax = max(cfg.ks)
    counts = ds.item_counts(upto)
    pop_group = _popularity_groups(counts)
    popular_set = np.zeros(ds.n_items, dtype=bool)
    popular_set[np.argsort(-counts, kind="stable")[: cfg.popular_top_n]] = True
    n_train_users = int((hist_len_all > 0).sum())

    all_top = rank_users(model, ds, hist, warm, kmax, cfg)
    all_hits = np.empty((len(warm), kmax), dtype=bool)
    for start in range(0, len(warm), cfg.batch_size):
        users = warm[start : start + cfg.batch_size]
        top = all_top[start : start + len(users)]
        rows = np.repeat(np.arange(len(users)), kmax)
        all_hits[start : start + len(users)] = (
            np.asarray(targets[users][rows, top.ravel()]).reshape(len(users), kmax) > 0
        )

    n_rel = n_targets_all[warm]
    per_user: dict[str, np.ndarray] = {}
    for k in cfg.ks:
        per_user[f"recall@{k}"] = M.recall_at_k(all_hits, n_rel, k)
        per_user[f"ndcg@{k}"] = M.ndcg_at_k(all_hits, n_rel, k)
        per_user[f"hitrate@{k}"] = M.hitrate_at_k(all_hits, k)
        per_user[f"mrr@{k}"] = M.mrr_at_k(all_hits, k)
        per_user[f"precision@{k}"] = M.precision_at_k(all_hits, k)
    k0 = cfg.ks[0]
    per_user[f"diversity@{k0}"] = M.intra_list_diversity(ds.item_cat_l1[all_top[:, :k0]])
    per_user[f"novelty@{k0}"] = M.novelty(all_top[:, :k0], counts, n_train_users)
    per_user[f"serendipity@{k0}"] = (all_hits[:, :k0] & ~popular_set[all_top[:, :k0]]).sum(axis=1) / float(k0)

    def summarise(
        arrays: dict[str, np.ndarray], idx: np.ndarray | None = None
    ) -> dict[str, dict[str, float]]:
        out = {}
        for name, values in arrays.items():
            v = values if idx is None else values[idx]
            mean, lo, hi = M.bootstrap_ci(v, cfg.n_boot, seed=cfg.seed)
            out[name] = {"value": mean, "ci_low": lo, "ci_high": hi}
        return out

    metrics = summarise(per_user)
    # list-level metrics (no per-user value, so no interval)
    for k in cfg.ks:
        metrics[f"coverage@{k}"] = {
            "value": len(np.unique(all_top[:, :k])) / ds.n_items,
            "ci_low": None,
            "ci_high": None,
        }
    rec_counts = counts[all_top[:, :k0]]
    metrics[f"avg_popularity@{k0}"] = {
        "value": float(rec_counts.mean()) if len(warm) else float("nan"),
        "ci_low": None,
        "ci_high": None,
    }
    metrics[f"cold_item_share@{k0}"] = {
        "value": float((rec_counts == 0).mean()) if len(warm) else float("nan"),
        "ci_low": None,
        "ci_high": None,
    }

    # ---- slices --------------------------------------------------------------------
    slices: dict[str, dict[str, dict[str, float]]] = {}
    core = {name: per_user[name] for name in (f"recall@{k0}", f"ndcg@{k0}", f"hitrate@{k0}")}
    hl = hist_len_all[warm]
    for label, mask in (
        ("history_1_4", hl <= 4),
        ("history_5_19", (hl >= 5) & (hl <= 19)),
        ("history_20_plus", hl >= 20),
    ):
        idx = np.flatnonzero(mask)
        if len(idx):
            slices[label] = {
                **summarise(core, idx),
                "n_users": {"value": float(len(idx)), "ci_low": None, "ci_high": None},
            }

    # item-group recall: of the relevant items in a group, what share appears in the top k?
    sub = targets[warm].tocsr()
    for label, gid in (("target_head", 0), ("target_torso", 1), ("target_tail", 2), ("target_cold_item", 3)):
        in_group = pop_group == gid
        rel_g = np.asarray(sub[:, in_group].sum(axis=1)).ravel()
        idx = np.flatnonzero(rel_g > 0)
        if len(idx) == 0:
            continue
        hit_g = (all_hits[:, :k0] & in_group[all_top[:, :k0]]).sum(axis=1)
        vals = hit_g[idx] / rel_g[idx]
        mean, lo, hi = M.bootstrap_ci(vals, cfg.n_boot, seed=cfg.seed)
        slices[label] = {
            f"recall@{k0}": {"value": mean, "ci_low": lo, "ci_high": hi},
            "n_users": {"value": float(len(idx)), "ci_low": None, "ci_high": None},
        }

    # per department of the user's most frequent history department
    dept_counts = np.zeros((ds.n_users, len(ds.depts)), dtype=np.int32)
    np.add.at(dept_counts, (np.repeat(np.arange(ds.n_users), hist_len_all), ds.item_dept[hist.items]), 1)
    main_dept = dept_counts[warm].argmax(axis=1)
    for dix, dept in enumerate(ds.depts):
        idx = np.flatnonzero(main_dept == dix)
        if len(idx) >= 30:
            slices[f"dept_{dept}"] = {
                **summarise({f"ndcg@{k0}": per_user[f"ndcg@{k0}"]}, idx),
                "n_users": {"value": float(len(idx)), "ci_low": None, "ci_high": None},
            }

    return EvalResult(
        model=model.name,
        family=model.family,
        split={VAL: "val", TEST: "test"}.get(cfg.split, str(cfg.split)),
        n_users=len(warm),
        n_cold_users=n_cold_users,
        metrics=metrics,
        slices=slices,
        seconds=time.time() - t0,
        extra={
            "ks": list(cfg.ks),
            "max_history": cfg.max_history,
            "exclude_seen": cfg.exclude_seen,
            "dataset_version": ds.version,
            "popular_top_n": cfg.popular_top_n,
        },
    )
