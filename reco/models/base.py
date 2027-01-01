"""The recommender interface.

Every model, whatever it is internally, answers one question:

    given each user's recent history, score every item in the catalog.

`score(batch)` returns a dense float32 matrix [n_users_in_batch, n_items]. Because models take a
history and not a user id, the same object serves dataset personas, brand-new visitors and the
offline evaluator. There is no separate "offline" implementation to drift from the served one.

Models that need PyTorch to train live in reco/train/ and export plain arrays or ONNX files that a
class in this package loads. Nothing in reco/models imports torch.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import scipy.sparse as sp

from reco.data.store import Dataset, Histories


@dataclass
class HistoryBatch:
    """Histories for a batch of users, oldest first.

    weights  per-event strength (a view counts less than a purchase); None means all ones
    now_ms   the moment of the request, for models that use recency in wall-clock time
    """

    items: list[np.ndarray]
    weights: list[np.ndarray] | None = None
    ts: list[np.ndarray] | None = None
    now_ms: int | None = None
    context: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.items)

    @classmethod
    def from_histories(
        cls, hist: Histories, users: np.ndarray, max_len: int | None = None, now_ms: int | None = None
    ):
        items, ts = [], []
        for u in users:
            a, b = hist.indptr[u], hist.indptr[u + 1]
            if max_len is not None and b - a > max_len:
                a = b - max_len
            items.append(hist.items[a:b])
            ts.append(hist.ts[a:b])
        return cls(items=items, ts=ts, now_ms=now_ms)

    def csr(self, n_items: int, recency_decay: float = 1.0, dtype=np.float32) -> sp.csr_matrix:
        """Users x items matrix. With recency_decay < 1 the k-th most recent event weighs decay**k."""
        lens = np.fromiter((len(x) for x in self.items), dtype=np.int64, count=len(self.items))
        indptr = np.concatenate(([0], np.cumsum(lens)))
        if indptr[-1] == 0:
            return sp.csr_matrix((len(self.items), n_items), dtype=dtype)
        cols = np.concatenate(self.items).astype(np.int32)
        if self.weights is not None:
            data = np.concatenate(self.weights).astype(dtype)
        else:
            data = np.ones(len(cols), dtype=dtype)
        if recency_decay < 1.0:
            # position from the end of each user's list: 0 for the most recent event
            pos_from_end = (
                np.concatenate([np.arange(n - 1, -1, -1) for n in lens]) if len(lens) else np.array([])
            )
            data = data * np.power(recency_decay, pos_from_end, dtype=np.float64).astype(dtype)
        mat = sp.csr_matrix((data, cols, indptr), shape=(len(self.items), n_items), dtype=dtype)
        mat.sum_duplicates()
        return mat

    def padded(self, max_len: int, pad: int = 0, offset: int = 1) -> np.ndarray:
        """Right-aligned [B, max_len] int64 matrix of (item + offset), padded on the left with `pad`."""
        out = np.full((len(self.items), max_len), pad, dtype=np.int64)
        for row, seq in enumerate(self.items):
            if len(seq):
                tail = seq[-max_len:]
                out[row, max_len - len(tail) :] = tail.astype(np.int64) + offset
        return out


class Recommender(ABC):
    """Base class. Subclasses set `name` and `family` and implement fit/score/_save/_load."""

    name: ClassVar[str] = "base"
    family: ClassVar[str] = "baseline"
    needs_torch_to_fit: ClassVar[bool] = False
    uses_history: ClassVar[bool] = True  # False for models that score every user identically

    def __init__(self, **params: Any) -> None:
        self.params: dict[str, Any] = params
        self.n_items: int = 0
        self.meta: dict[str, Any] = {}

    # -- training ------------------------------------------------------------------
    @abstractmethod
    def fit(self, ds: Dataset, upto: int = 0) -> Recommender:
        """Fit on interactions with split code <= upto."""

    # -- inference -----------------------------------------------------------------
    @abstractmethod
    def score(self, batch: HistoryBatch) -> np.ndarray:
        """Return float32 scores [len(batch), n_items]. Higher is better."""

    def score_among(self, batch: HistoryBatch, items: np.ndarray) -> np.ndarray:
        """Scores [len(batch), len(items)] when only `items` may be recommended.

        For a model that scores every item these are columns of `score`. A model that searches
        for its best items instead (semantic IDs) searches among `items` only, and overrides this.
        """
        return np.asarray(self.score(batch))[:, items]

    def similar_items(self, item: int, k: int = 50) -> tuple[np.ndarray, np.ndarray]:
        """Item-to-item neighbours. Default: score a one-item history."""
        scores = self.score(HistoryBatch(items=[np.array([item], dtype=np.int32)]))[0].copy()
        scores[item] = -np.inf
        top = best_k(scores, min(k, self.n_items - 1))
        return top.astype(np.int32), scores[top].astype(np.float32)

    # -- persistence ---------------------------------------------------------------
    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self._save(path)
        (path / "model.json").write_text(
            json.dumps(
                {
                    "class": type(self).__name__,
                    "name": self.name,
                    "family": self.family,
                    "n_items": self.n_items,
                    "params": self.params,
                    "meta": self.meta,
                },
                indent=2,
                default=_jsonable,
            )
        )

    @classmethod
    def load(cls, path: Path) -> Recommender:
        info = json.loads((path / "model.json").read_text())
        obj = cls(**info["params"])
        obj.n_items = info["n_items"]
        obj.meta = info.get("meta", {})
        if info.get("name") and info["name"] != obj.name:
            obj.name = info["name"]
        obj._load(path)
        return obj

    @abstractmethod
    def _save(self, path: Path) -> None: ...

    @abstractmethod
    def _load(self, path: Path) -> None: ...


def _jsonable(x: Any) -> Any:
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(f"not JSON serialisable: {type(x)}")


# --------------------------------------------------------------------------------------
# shared building blocks
# --------------------------------------------------------------------------------------


def best_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest scores of one row, best first; of equal scores the lower index first.

    The rule holds at the cut too. `argpartition` alone returns an arbitrary choice among the items
    that share the k-th score, and which ones depends on the NumPy build and the CPU, so every item
    at or above the cut is collected first and the order decides.
    """
    k = min(int(k), len(scores))
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    if len(scores) > k:
        cut = -np.partition(-scores, k - 1)[k - 1]
        cand = np.flatnonzero(scores >= cut)
    else:
        cand = np.arange(len(scores))
    return cand[np.lexsort((cand, -scores[cand]))[:k]]


def topk_sparse(mat: sp.spmatrix | np.ndarray, k: int, drop_diagonal: bool = True) -> sp.csr_matrix:
    """Keep the k largest entries of each row of an item x item matrix. Returns CSR float32.

    Of equal entries the lower column is kept and comes first (`best_k`), so a table built from the
    same counts is the same table on every machine.
    """
    if sp.issparse(mat):
        mat = mat.tocsr().astype(np.float32)
        n = mat.shape[0]
        if drop_diagonal:
            mat = mat.copy()
            mat.setdiag(0)
            mat.eliminate_zeros()
        indptr = [0]
        cols: list[np.ndarray] = []
        vals: list[np.ndarray] = []
        for row in range(n):
            a, b = mat.indptr[row], mat.indptr[row + 1]
            data, idx = mat.data[a:b], mat.indices[a:b]
            if len(data) > k:
                cut = -np.partition(-data, k - 1)[k - 1]
                keep = data >= cut
                data, idx = data[keep], idx[keep]
            order = np.lexsort((idx, -data))[:k]
            cols.append(idx[order])
            vals.append(data[order])
            indptr.append(indptr[-1] + len(order))
        return sp.csr_matrix(
            (
                np.concatenate(vals) if vals else np.array([], np.float32),
                np.concatenate(cols) if cols else np.array([], np.int32),
                np.array(indptr),
            ),
            shape=mat.shape,
            dtype=np.float32,
        )
    dense = np.array(mat, dtype=np.float32, copy=True)
    n = dense.shape[0]
    if drop_diagonal and dense.shape[0] == dense.shape[1]:
        np.fill_diagonal(dense, -np.inf)
    k = min(k, dense.shape[1] - 1)
    idx = np.argpartition(-dense, k - 1, axis=1)[:, :k]
    val = np.take_along_axis(dense, idx, axis=1)
    order = np.lexsort((idx, -val), axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    val = np.take_along_axis(val, order, axis=1)
    for row in np.flatnonzero((dense >= val[:, -1:]).sum(axis=1) > k):  # a tie through the cut
        idx[row] = best_k(dense[row], k)
        val[row] = dense[row, idx[row]]
    val[~np.isfinite(val)] = 0.0
    rows = np.repeat(np.arange(n), k)
    out = sp.csr_matrix((val.ravel(), (rows, idx.ravel())), shape=dense.shape, dtype=np.float32)
    out.eliminate_zeros()
    return out


class ItemToItem(Recommender):
    """A model that is fully described by a sparse item x item weight matrix W.

    Scoring a user is one sparse product: scores = history_vector @ W.
    Serving cost is a lookup of the rows for the items in the history.
    """

    family = "item-item"
    default_topk: ClassVar[int] = 100

    def __init__(self, topk: int | None = None, recency_decay: float = 1.0, **params: Any) -> None:
        super().__init__(topk=topk or self.default_topk, recency_decay=recency_decay, **params)
        self.W: sp.csr_matrix | None = None

    def score(self, batch: HistoryBatch) -> np.ndarray:
        assert self.W is not None, "model is not fitted"
        hist = batch.csr(self.n_items, recency_decay=float(self.params.get("recency_decay", 1.0)))
        return np.asarray((hist @ self.W).todense(), dtype=np.float32)

    def similar_items(self, item: int, k: int = 50) -> tuple[np.ndarray, np.ndarray]:
        assert self.W is not None
        a, b = self.W.indptr[item], self.W.indptr[item + 1]
        idx, val = self.W.indices[a:b], self.W.data[a:b]
        order = np.argsort(-val, kind="stable")[:k]
        return idx[order].astype(np.int32), val[order].astype(np.float32)

    def _save(self, path: Path) -> None:
        assert self.W is not None
        sp.save_npz(path / "W.npz", self.W.astype(np.float32), compressed=True)

    def _load(self, path: Path) -> None:
        self.W = sp.load_npz(path / "W.npz").tocsr().astype(np.float32)


class EmbeddingModel(Recommender):
    """A model described by an item embedding matrix and a rule for turning a history into a
    user vector. Scores are dot products (plus an optional per-item bias)."""

    family = "latent"

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self.item_emb: np.ndarray | None = None  # [n_items, d] float32
        self.item_bias: np.ndarray | None = None  # [n_items] float32 or None

    def user_vectors(self, batch: HistoryBatch) -> np.ndarray:
        """Default: recency-weighted mean of the history's item embeddings."""
        assert self.item_emb is not None
        hist = batch.csr(self.n_items, recency_decay=float(self.params.get("recency_decay", 1.0)))
        sums = hist @ self.item_emb
        norm = np.asarray(hist.sum(axis=1)).ravel()
        norm[norm == 0] = 1.0
        return (sums / norm[:, None]).astype(np.float32)

    def score(self, batch: HistoryBatch) -> np.ndarray:
        assert self.item_emb is not None, "model is not fitted"
        scores = self.user_vectors(batch) @ self.item_emb.T
        if self.item_bias is not None:
            scores = scores + self.item_bias[None, :]
        return scores.astype(np.float32, copy=False)

    def similar_items(self, item: int, k: int = 50) -> tuple[np.ndarray, np.ndarray]:
        assert self.item_emb is not None
        emb = self.item_emb
        norms = np.linalg.norm(emb, axis=1) + 1e-9
        sims = (emb @ emb[item]) / (norms * norms[item])
        sims[item] = -np.inf
        top = best_k(sims, min(k, self.n_items - 1))
        return top.astype(np.int32), sims[top].astype(np.float32)

    def _save(self, path: Path) -> None:
        assert self.item_emb is not None
        np.save(path / "item_emb.npy", self.item_emb.astype(np.float32))
        if self.item_bias is not None:
            np.save(path / "item_bias.npy", self.item_bias.astype(np.float32))

    def _load(self, path: Path) -> None:
        self.item_emb = np.load(path / "item_emb.npy")
        bias = path / "item_bias.npy"
        self.item_bias = np.load(bias) if bias.exists() else None
