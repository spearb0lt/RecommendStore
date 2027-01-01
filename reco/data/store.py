"""In-memory view of the processed dataset, shared by training, evaluation and export.

Split codes: 0 = train, 1 = validation, 2 = test (a single global time cut for all users).
`upto` everywhere means "use interactions whose split code is <= upto".
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

from reco import config

TRAIN, VAL, TEST = 0, 1, 2


@dataclass
class Histories:
    """Per-user chronological item lists in CSR layout."""

    indptr: np.ndarray  # int64 [n_users + 1]
    items: np.ndarray  # int32
    ts: np.ndarray  # int64 (ms)

    def of(self, user: int) -> np.ndarray:
        return self.items[self.indptr[user] : self.indptr[user + 1]]

    def ts_of(self, user: int) -> np.ndarray:
        return self.ts[self.indptr[user] : self.indptr[user + 1]]

    def lengths(self) -> np.ndarray:
        return np.diff(self.indptr)


@dataclass
class Dataset:
    n_users: int
    n_items: int
    user: np.ndarray  # int32, sorted by (ts, user, item)
    item: np.ndarray  # int32
    ts: np.ndarray  # int64 ms
    rating: np.ndarray  # float32
    split: np.ndarray  # int8
    basket: np.ndarray  # int32
    # item side
    item_dept: np.ndarray  # int16 index into `depts`
    item_cat: np.ndarray  # int32 leaf category id
    item_cat_l1: np.ndarray  # int32 level-1 category id
    item_price: np.ndarray  # float32
    depts: list[str]
    t_val: int
    t_test: int
    version: str
    root: Path = field(default=config.PROCESSED)

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, root: Path | None = None) -> Dataset:
        root = root or config.PROCESSED
        inter = pl.read_parquet(root / "interactions.parquet")
        items = pl.read_parquet(
            root / "items.parquet", columns=["item_idx", "dept", "category_id", "category_l1_id", "price"]
        ).sort("item_idx")
        split = json.loads((root / "split.json").read_text())
        manifest = json.loads((root / "manifest.json").read_text())
        depts = sorted(items["dept"].unique().to_list())
        dept_ix = {d: i for i, d in enumerate(depts)}
        n_users = int(inter["user_idx"].max()) + 1
        return cls(
            n_users=n_users,
            n_items=items.height,
            user=inter["user_idx"].to_numpy().astype(np.int32),
            item=inter["item_idx"].to_numpy().astype(np.int32),
            ts=inter["ts"].to_numpy().astype(np.int64),
            rating=inter["rating"].to_numpy().astype(np.float32),
            split=inter["split"].to_numpy().astype(np.int8),
            basket=inter["basket_id"].to_numpy().astype(np.int32),
            item_dept=np.array([dept_ix[d] for d in items["dept"].to_list()], dtype=np.int16),
            item_cat=items["category_id"].to_numpy().astype(np.int32),
            item_cat_l1=items["category_l1_id"].to_numpy().astype(np.int32),
            item_price=items["price"].to_numpy().astype(np.float32),
            depts=depts,
            t_val=int(split["t_val_ms"]),
            t_test=int(split["t_test_ms"]),
            version=manifest["dataset_version"],
            root=root,
        )

    @cached_property
    def items_frame(self) -> pl.DataFrame:
        return pl.read_parquet(self.root / "items.parquet").sort("item_idx")

    # ------------------------------------------------------------------ views
    def mask(self, upto: int) -> np.ndarray:
        return self.split <= upto

    def cut_ts(self, upto: int) -> int:
        """First timestamp NOT included when training with `upto`."""
        return {TRAIN: self.t_val, VAL: self.t_test}.get(upto, int(self.ts.max()) + 1)

    def matrix(self, upto: int = TRAIN, dtype=np.float32) -> sp.csr_matrix:
        """Binary user x item interaction matrix."""
        m = self.mask(upto)
        mat = sp.csr_matrix(
            (np.ones(int(m.sum()), dtype=dtype), (self.user[m], self.item[m])),
            shape=(self.n_users, self.n_items),
        )
        mat.sum_duplicates()
        mat.data[:] = 1
        return mat

    def histories(self, upto: int = TRAIN) -> Histories:
        m = self.mask(upto)
        u, i, t = self.user[m], self.item[m], self.ts[m]
        order = np.lexsort((i, t, u))  # by user, then time
        u, i, t = u[order], i[order], t[order]
        indptr = np.zeros(self.n_users + 1, dtype=np.int64)
        np.add.at(indptr, u + 1, 1)
        np.cumsum(indptr, out=indptr)
        return Histories(indptr=indptr, items=i.astype(np.int32), ts=t.astype(np.int64))

    def targets(self, split: int) -> sp.csr_matrix:
        """User x item matrix of the interactions that fall in exactly `split`."""
        m = self.split == split
        mat = sp.csr_matrix(
            (np.ones(int(m.sum()), dtype=np.float32), (self.user[m], self.item[m])),
            shape=(self.n_users, self.n_items),
        )
        mat.sum_duplicates()
        mat.data[:] = 1
        return mat

    def item_counts(self, upto: int = TRAIN) -> np.ndarray:
        return np.bincount(self.item[self.mask(upto)], minlength=self.n_items).astype(np.int64)

    def item_first_ts(self, upto: int = TRAIN) -> np.ndarray:
        """First interaction time per item within `upto`; items never seen get int64 max."""
        m = self.mask(upto)
        out = np.full(self.n_items, np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(out, self.item[m], self.ts[m])
        return out

    def baskets(self, upto: int = TRAIN, min_size: int = 2, max_size: int = 30) -> sp.csr_matrix:
        """Basket x item matrix (a basket is one user's interactions on one UTC day)."""
        m = self.mask(upto)
        b, i = self.basket[m], self.item[m]
        _, inv = np.unique(b, return_inverse=True)
        mat = sp.csr_matrix(
            (np.ones(len(i), dtype=np.float32), (inv, i)), shape=(int(inv.max()) + 1, self.n_items)
        )
        mat.sum_duplicates()
        mat.data[:] = 1
        sizes = np.asarray(mat.sum(axis=1)).ravel()
        return mat[(sizes >= min_size) & (sizes <= max_size)]
