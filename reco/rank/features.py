"""Feature rows for the ranker: one row per (history, candidate item).

Leakage rules, the hard part of a ranker:

  * Item statistics (popularity, recent popularity, mean rating, age) are computed from interactions
    up to a cut and from nothing later. Training rows use the table cut at the end of the training
    period, because their labels are the validation period. The catalog's own `rating_avg` and
    `rating_count` are NOT used: they are a 2023 snapshot and would carry the future into the past.
  * History features use only the history handed in, which ends before the label period.
  * Retriever features come from models fitted on the same cut as the table.

Three groups of features:

  retrieval   for each retriever: the item's rank in its list and its score rescaled to [0, 1]
              inside the list (missing when the retriever did not propose the item); how many
              retrievers proposed it; its reciprocal-rank-fusion score
  item        popularity, recent popularity, mean rating, price, age, department
  history     how much of the history shares the item's category, leaf category, department and
              brand; price against the history's typical price; text similarity to the history
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from reco.data.store import Dataset
from reco.rank.candidates import RRF_K

DAY_MS = 86_400_000

STATIC = (
    "n_lists",
    "rrf",
    "log_pop",
    "log_recent",
    "mean_rating",
    "price_log",
    "age_days",
    "dept",
    "hist_len",
    "share_l1",
    "share_leaf",
    "share_dept",
    "share_brand",
    "last_same_l1",
    "price_vs_hist",
    "text_cos_mean",
    "text_cos_last",
    "text_cos_max",
)
CATEGORICAL = ("dept",)

_LABELS = {
    "n_lists": "Retrievers that proposed it",
    "rrf": "Merged retrieval score",
    "log_pop": "Popularity",
    "log_recent": "Recent popularity",
    "mean_rating": "Mean rating",
    "price_log": "Price",
    "age_days": "Days in the catalog",
    "dept": "Department",
    "hist_len": "Length of your history",
    "share_l1": "History in the same category",
    "share_leaf": "History in the same sub-category",
    "share_dept": "History in the same department",
    "share_brand": "History from the same brand",
    "last_same_l1": "Same category as the last item",
    "price_vs_hist": "Price against your usual price",
    "text_cos_mean": "Text similarity to your history",
    "text_cos_last": "Text similarity to the last item",
    "text_cos_max": "Text similarity to a recent item",
}


def feature_names(sources: Sequence[str]) -> list[str]:
    names: list[str] = []
    for s in sources:
        names += [f"rank_in_{s}", f"score_in_{s}"]  # LightGBM rejects ":" and other JSON characters
    return names + list(STATIC)


def label(feature: str) -> str:
    """A readable name for the inspector."""
    if feature.startswith("rank_in_"):
        return f"Rank in {feature[8:]}"
    if feature.startswith("score_in_"):
        return f"Score in {feature[9:]}"
    return _LABELS.get(feature, feature)


@dataclass
class ItemTable:
    """Per-item columns, all computed from interactions up to `cut_ms` (exclusive)."""

    log_pop: np.ndarray  # float32, log1p of interactions
    log_recent: np.ndarray  # float32, log1p of interactions in the last `recent_days`
    mean_rating: np.ndarray  # float32, NaN when the item has no rating yet
    price_log: np.ndarray  # float32, log1p of the price, NaN when unknown
    age_days: np.ndarray  # float32, days since the first interaction, NaN when never seen
    dept: np.ndarray  # int16
    cat: np.ndarray  # int32 leaf category id
    cat_l1: np.ndarray  # int32
    brand: np.ndarray  # int32 code, 0 = unknown
    cut_ms: int

    @property
    def n_items(self) -> int:
        return len(self.log_pop)

    @classmethod
    def build(
        cls, ds: Dataset, upto: int, brands: Sequence[str] | None = None, recent_days: int = 90
    ) -> ItemTable:
        mask = ds.mask(upto)
        cut = int(ds.cut_ts(upto))
        items, ts = ds.item[mask], ds.ts[mask]
        counts = np.bincount(items, minlength=ds.n_items).astype(np.float64)
        recent = np.bincount(items[ts >= cut - recent_days * DAY_MS], minlength=ds.n_items)
        rating = ds.rating[mask].astype(np.float64)
        rated = np.isfinite(rating)
        rating_sum = np.bincount(items[rated], weights=rating[rated], minlength=ds.n_items)
        rating_n = np.bincount(items[rated], minlength=ds.n_items)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_rating = np.where(rating_n > 0, rating_sum / np.maximum(rating_n, 1), np.nan)
        first = ds.item_first_ts(upto)
        seen = counts > 0
        age = np.where(seen, (cut - np.where(seen, first, cut)) / DAY_MS, np.nan)
        price = ds.item_price.astype(np.float64)
        price_log = np.where(np.isfinite(price) & (price > 0), np.log1p(np.maximum(price, 0.0)), np.nan)
        if brands is None:
            brand = np.zeros(ds.n_items, dtype=np.int32)
        else:
            norm = np.array([(b or "").strip().lower() for b in brands], dtype=object)
            _, codes = np.unique(norm, return_inverse=True)
            brand = np.where(norm == "", 0, codes + 1).astype(np.int32)
        return cls(
            log_pop=np.log1p(counts).astype(np.float32),
            log_recent=np.log1p(recent).astype(np.float32),
            mean_rating=mean_rating.astype(np.float32),
            price_log=price_log.astype(np.float32),
            age_days=age.astype(np.float32),
            dept=ds.item_dept.astype(np.int16),
            cat=ds.item_cat.astype(np.int32),
            cat_l1=ds.item_cat_l1.astype(np.int32),
            brand=brand,
            cut_ms=cut,
        )

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path,
            log_pop=self.log_pop,
            log_recent=self.log_recent,
            mean_rating=self.mean_rating,
            price_log=self.price_log,
            age_days=self.age_days,
            dept=self.dept,
            cat=self.cat,
            cat_l1=self.cat_l1,
            brand=self.brand,
            cut_ms=np.int64(self.cut_ms),
        )

    @classmethod
    def load(cls, path: Path) -> ItemTable:
        with np.load(path) as z:
            return cls(**{k: z[k] for k in z.files if k != "cut_ms"}, cut_ms=int(z["cut_ms"]))


def build(
    table: ItemTable,
    sources: Sequence[str],
    history: np.ndarray,
    cands: np.ndarray,
    lists: Mapping[str, tuple[np.ndarray, np.ndarray]],
    vectors: np.ndarray | None = None,
) -> np.ndarray:
    """Feature matrix [len(cands), n_features] in the order of `feature_names(sources)`.

    `lists[name]` is one retriever's ranked list for this history: (item ids best first, scores).
    Missing values are NaN, which LightGBM handles natively.
    """
    cands = np.asarray(cands, dtype=np.int64)
    history = np.asarray(history, dtype=np.int64)
    n = len(cands)
    n_ret = 2 * len(sources)
    X = np.full((n, n_ret + len(STATIC)), np.nan, dtype=np.float32)
    if n == 0:
        return X
    col = {name: n_ret + j for j, name in enumerate(STATIC)}

    order = np.argsort(cands, kind="stable")
    sorted_c = cands[order]
    n_lists = np.zeros(n, dtype=np.float32)
    rrf = np.zeros(n, dtype=np.float64)
    for j, name in enumerate(sources):
        got = lists.get(name)
        if got is None or len(got[0]) == 0:
            continue
        ids, sc = np.asarray(got[0], dtype=np.int64), np.asarray(got[1], dtype=np.float64)
        pos = np.minimum(np.searchsorted(sorted_c, ids), n - 1)
        ok = sorted_c[pos] == ids
        rows = order[pos[ok]]
        ranks = np.flatnonzero(ok)
        lo, hi = float(sc.min()), float(sc.max())
        rel = (sc[ok] - lo) / (hi - lo) if hi > lo else np.ones(int(ok.sum()))
        X[rows, 2 * j] = ranks
        X[rows, 2 * j + 1] = rel
        n_lists[rows] += 1
        rrf[rows] += 1.0 / (RRF_K + ranks + 1)
    X[:, col["n_lists"]] = n_lists
    X[:, col["rrf"]] = rrf

    X[:, col["log_pop"]] = table.log_pop[cands]
    X[:, col["log_recent"]] = table.log_recent[cands]
    X[:, col["mean_rating"]] = table.mean_rating[cands]
    X[:, col["price_log"]] = table.price_log[cands]
    X[:, col["age_days"]] = table.age_days[cands]
    X[:, col["dept"]] = table.dept[cands]

    X[:, col["hist_len"]] = len(history)
    if len(history):
        h = history[-200:]
        for name, column in (
            ("share_l1", table.cat_l1),
            ("share_leaf", table.cat),
            ("share_dept", table.dept),
        ):
            X[:, col[name]] = (column[cands][:, None] == column[h][None, :]).mean(axis=1)
        cb, hb = table.brand[cands], table.brand[h]
        X[:, col["share_brand"]] = ((cb[:, None] == hb[None, :]) & (cb[:, None] > 0)).mean(axis=1)
        X[:, col["last_same_l1"]] = table.cat_l1[cands] == table.cat_l1[h[-1]]
        hist_price = table.price_log[h]
        if np.isfinite(hist_price).any():
            X[:, col["price_vs_hist"]] = table.price_log[cands] - float(np.nanmedian(hist_price))
        if vectors is not None:
            cv = np.asarray(vectors[cands], dtype=np.float32)
            hv = np.asarray(vectors[h[-20:]], dtype=np.float32)
            mean = hv.mean(axis=0)
            norm = float(np.linalg.norm(mean))
            if norm > 1e-6:
                X[:, col["text_cos_mean"]] = cv @ (mean / norm)
            X[:, col["text_cos_last"]] = cv @ hv[-1]
            X[:, col["text_cos_max"]] = (cv @ hv[-5:].T).max(axis=1)
    return X
