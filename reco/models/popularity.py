"""Non-personalised baselines. They are the floor every other model must clear, the fallback for
visitors with no history, and (Random) the reference policy for off-policy evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from reco.data.store import Dataset
from reco.models.base import HistoryBatch, Recommender


class RandomRecommender(Recommender):
    """Uniform random scores. Deterministic per (seed, history) so results are reproducible."""

    name = "random"
    family = "baseline"
    uses_history = False

    def __init__(self, seed: int = 0, **params) -> None:
        super().__init__(seed=seed, **params)

    def fit(self, ds: Dataset, upto: int = 0) -> RandomRecommender:
        self.n_items = ds.n_items
        return self

    def score(self, batch: HistoryBatch) -> np.ndarray:
        out = np.empty((len(batch), self.n_items), dtype=np.float32)
        for row, items in enumerate(batch.items):
            key = int(items.sum()) * 1_000_003 + len(items) if len(items) else 0
            rng = np.random.default_rng([int(self.params["seed"]), key, int(batch.context.get("nonce", 0))])
            out[row] = rng.random(self.n_items, dtype=np.float32)
        return out

    def _save(self, path: Path) -> None: ...

    def _load(self, path: Path) -> None: ...


class _VectorScorer(Recommender):
    """Base for models whose output is one score vector shared by all users."""

    uses_history = False

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.vec: np.ndarray | None = None

    def score(self, batch: HistoryBatch) -> np.ndarray:
        assert self.vec is not None, "model is not fitted"
        return np.broadcast_to(self.vec, (len(batch), self.n_items)).astype(np.float32, copy=True)

    def _save(self, path: Path) -> None:
        np.save(path / "vec.npy", self.vec)

    def _load(self, path: Path) -> None:
        self.vec = np.load(path / "vec.npy")


class MostPopular(_VectorScorer):
    """Interaction count in the training period."""

    name = "popular"
    family = "baseline"

    def fit(self, ds: Dataset, upto: int = 0) -> MostPopular:
        self.n_items = ds.n_items
        self.vec = ds.item_counts(upto).astype(np.float32)
        return self


class Trending(_VectorScorer):
    """Exponentially time-decayed interaction count: recent interactions weigh more.

    half_life_days  an interaction this old counts half as much as one made at the cut
    """

    name = "trending"
    family = "baseline"

    def __init__(self, half_life_days: float = 30.0, **params) -> None:
        super().__init__(half_life_days=half_life_days, **params)

    def fit(self, ds: Dataset, upto: int = 0) -> Trending:
        self.n_items = ds.n_items
        m = ds.mask(upto)
        now = ds.cut_ts(upto)
        age_days = (now - ds.ts[m]) / 86_400_000.0
        weight = np.power(0.5, age_days / float(self.params["half_life_days"]))
        self.vec = np.bincount(ds.item[m], weights=weight, minlength=ds.n_items).astype(np.float32)
        self.meta["as_of_ms"] = int(now)
        return self


class CategoryPopular(Recommender):
    """Popularity conditioned on the user's own category mix.

    score(item) = sum over categories c of  P(c | user history) * popularity of item within c
    plus a small share of global popularity so unseen categories are not zeroed out.
    A user with no history gets global popularity.
    """

    name = "category_popular"
    family = "baseline"

    def __init__(self, level: str = "l1", global_mix: float = 0.1, **params) -> None:
        super().__init__(level=level, global_mix=global_mix, **params)
        self.pop_in_cat: np.ndarray | None = None
        self.global_pop: np.ndarray | None = None
        self.item_cat: np.ndarray | None = None
        self.n_cats: int = 0

    def fit(self, ds: Dataset, upto: int = 0) -> CategoryPopular:
        self.n_items = ds.n_items
        cats = ds.item_cat_l1 if self.params["level"] == "l1" else ds.item_dept.astype(np.int32)
        _, self.item_cat = np.unique(cats, return_inverse=True)
        self.item_cat = self.item_cat.astype(np.int32)
        self.n_cats = int(self.item_cat.max()) + 1
        counts = ds.item_counts(upto).astype(np.float64)
        per_cat_max = np.zeros(self.n_cats)
        np.maximum.at(per_cat_max, self.item_cat, counts)
        per_cat_max[per_cat_max == 0] = 1.0
        self.pop_in_cat = (counts / per_cat_max[self.item_cat]).astype(
            np.float32
        )  # in [0, 1] within a category
        self.global_pop = (counts / max(counts.max(), 1.0)).astype(np.float32)
        return self

    def score(self, batch: HistoryBatch) -> np.ndarray:
        assert self.pop_in_cat is not None and self.item_cat is not None and self.global_pop is not None
        mix = float(self.params["global_mix"])
        out = np.empty((len(batch), self.n_items), dtype=np.float32)
        for row, items in enumerate(batch.items):
            if len(items) == 0:
                out[row] = self.global_pop
                continue
            share = np.bincount(self.item_cat[items], minlength=self.n_cats).astype(np.float32)
            share /= share.sum()
            out[row] = (1 - mix) * share[self.item_cat] * self.pop_in_cat + mix * self.global_pop
        return out

    def _save(self, path: Path) -> None:
        np.savez(
            path / "arrays.npz",
            pop_in_cat=self.pop_in_cat,
            global_pop=self.global_pop,
            item_cat=self.item_cat,
        )

    def _load(self, path: Path) -> None:
        z = np.load(path / "arrays.npz")
        self.pop_in_cat, self.global_pop, self.item_cat = z["pop_in_cat"], z["global_pop"], z["item_cat"]
        self.n_cats = int(self.item_cat.max()) + 1


class CategoryAffinity(Recommender):
    """Scores items by how much of the history falls in the item's category, and by nothing else.

    It deliberately ignores popularity, so it can rank cold-start items that have no interactions:
    the "New and noteworthy" rail uses it until content embeddings are available. With an empty
    history every item scores the same, and the exploration layer then draws uniformly, which is the
    right behaviour for items nothing is known about.
    """

    name = "category_affinity"
    family = "content"

    def __init__(self, dept_weight: float = 0.3, recency_decay: float = 0.9, **params) -> None:
        super().__init__(dept_weight=dept_weight, recency_decay=recency_decay, **params)
        self.item_l1: np.ndarray | None = None
        self.item_dept: np.ndarray | None = None

    def fit(self, ds: Dataset, upto: int = 0) -> CategoryAffinity:
        self.n_items = ds.n_items
        _, l1 = np.unique(ds.item_cat_l1, return_inverse=True)
        self.item_l1 = l1.astype(np.int32)
        self.item_dept = ds.item_dept.astype(np.int32)
        return self

    def score(self, batch: HistoryBatch) -> np.ndarray:
        assert self.item_l1 is not None and self.item_dept is not None
        n_l1, n_dept = int(self.item_l1.max()) + 1, int(self.item_dept.max()) + 1
        decay, w_dept = float(self.params["recency_decay"]), float(self.params["dept_weight"])
        out = np.zeros((len(batch), self.n_items), dtype=np.float32)
        for row, items in enumerate(batch.items):
            if len(items) == 0:
                continue
            w = np.power(decay, np.arange(len(items) - 1, -1, -1, dtype=np.float64))
            w /= w.sum()
            l1 = np.bincount(self.item_l1[items], weights=w, minlength=n_l1)
            dept = np.bincount(self.item_dept[items], weights=w, minlength=n_dept)
            out[row] = (l1[self.item_l1] + w_dept * dept[self.item_dept]).astype(np.float32)
        return out

    def _save(self, path: Path) -> None:
        np.save(path / "item_l1.npy", self.item_l1)
        np.save(path / "item_dept.npy", self.item_dept)

    def _load(self, path: Path) -> None:
        self.item_l1 = np.load(path / "item_l1.npy")
        self.item_dept = np.load(path / "item_dept.npy")
