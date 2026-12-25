"""Latent-factor models served from an item embedding matrix.

ALS        implicit-feedback matrix factorisation with an exact fold-in for new histories
Pooled     any trained item embedding (BPR, LightGCN, content) with a mean-pooled user vector
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from reco.data.store import Dataset
from reco.models.base import EmbeddingModel, HistoryBatch


class ALS(EmbeddingModel):
    """Implicit ALS (Hu, Koren & Volinsky, ICDM 2008), tuned as in Rendle et al. (2021).

    Training uses the `implicit` library. Serving does not: a user vector is the closed-form
    least-squares solution for that user's history given the item factors Y,

        x_u = (Y^T C_u Y + reg I)^-1  Y^T C_u p_u ,   C_u = 1 + alpha on observed items

    which is the same update ALS applies to a user during training. So a visitor who clicked
    two items a second ago gets a proper ALS vector without retraining.
    """

    name = "als"
    family = "latent"

    def __init__(
        self,
        factors: int = 96,
        regularization: float = 0.05,
        alpha: float = 20.0,
        iterations: int = 20,
        seed: int = 0,
        **p,
    ) -> None:
        super().__init__(
            factors=factors, regularization=regularization, alpha=alpha, iterations=iterations, seed=seed, **p
        )
        self.yty: np.ndarray | None = None

    def fit(self, ds: Dataset, upto: int = 0) -> ALS:
        from implicit.als import AlternatingLeastSquares  # training-only dependency

        t0 = time.time()
        self.n_items = ds.n_items
        mat = ds.matrix(upto).astype(np.float32)
        model = AlternatingLeastSquares(
            factors=int(self.params["factors"]),
            regularization=float(self.params["regularization"]),
            alpha=float(self.params["alpha"]),
            iterations=int(self.params["iterations"]),
            random_state=int(self.params["seed"]),
            use_gpu=False,
        )
        # implicit runs its own thread pool; BLAS threads on top of it oversubscribe the CPU badly
        try:
            from threadpoolctl import threadpool_limits

            with threadpool_limits(limits=1, user_api="blas"):
                model.fit(mat, show_progress=False)
        except ImportError:
            model.fit(mat, show_progress=False)
        self.item_emb = np.asarray(model.item_factors, dtype=np.float32)
        self._prepare()
        self.meta["fit_seconds"] = round(time.time() - t0, 1)
        return self

    def _prepare(self) -> None:
        assert self.item_emb is not None
        y = self.item_emb.astype(np.float64)
        self.yty = y.T @ y

    def user_vectors(self, batch: HistoryBatch) -> np.ndarray:
        assert self.item_emb is not None and self.yty is not None
        f = self.item_emb.shape[1]
        reg = float(self.params["regularization"])
        alpha = float(self.params["alpha"])
        out = np.zeros((len(batch), f), dtype=np.float32)
        eye = np.eye(f) * reg
        for row, items in enumerate(batch.items):
            if len(items) == 0:
                continue
            raw_items = items
            items = np.unique(raw_items)
            if batch.weights is None:
                w = np.ones(len(items))
            else:  # an item seen several times keeps its strongest signal
                w = np.zeros(len(items))
                np.maximum.at(w, np.searchsorted(items, raw_items), batch.weights[row])
            y_u = self.item_emb[items].astype(np.float64)
            # Same system implicit solves in training (checked against implicit 0.7.3, cpu/als.py):
            # confidence c = alpha * strength;  A = YtY + reg*I + sum (c - 1) y y^T;  b = sum c y
            conf = alpha * w
            a = self.yty + (y_u * (conf - 1.0)[:, None]).T @ y_u + eye
            b = (conf[:, None] * y_u).sum(axis=0)
            out[row] = np.linalg.solve(a, b)
        return out

    def _load(self, path: Path) -> None:
        super()._load(path)
        self._prepare()


class PooledEmbedding(EmbeddingModel):
    """Serve any item embedding matrix with a recency-weighted mean-pooled user vector.

    Used for embeddings trained elsewhere (BPR, LightGCN, text and image encoders). `l2_normalize`
    turns dot products into cosine similarity, which suits content embeddings.
    """

    name = "pooled"
    family = "latent"

    def __init__(
        self,
        label: str = "pooled",
        l2_normalize: bool = False,
        recency_decay: float = 1.0,
        family: str = "latent",
        **p,
    ):
        super().__init__(
            label=label, l2_normalize=l2_normalize, recency_decay=recency_decay, family=family, **p
        )
        self.name = label
        self.family = family

    def set_embeddings(self, item_emb: np.ndarray, item_bias: np.ndarray | None = None) -> PooledEmbedding:
        emb = np.asarray(item_emb, dtype=np.float32)
        if self.params["l2_normalize"]:
            emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
        self.item_emb = emb
        self.item_bias = None if item_bias is None else np.asarray(item_bias, dtype=np.float32)
        self.n_items = emb.shape[0]
        return self

    def fit(self, ds: Dataset, upto: int = 0) -> PooledEmbedding:
        raise RuntimeError("PooledEmbedding is not trained here; use set_embeddings() with a trained matrix")

    def user_vectors(self, batch: HistoryBatch) -> np.ndarray:
        vec = super().user_vectors(batch)
        if self.params["l2_normalize"]:
            vec = vec / (np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9)
        return vec


class GraphPooled(EmbeddingModel):
    """LightGCN without user-id embeddings, so that it works for any history.

    Training (reco.train.pooled) learns one embedding per item, E0, and propagates it over the
    user-item graph with the symmetric normalisation of He et al. (SIGIR 2020). A user has no
    embedding of their own, so every odd layer of the items and every even layer of the users is
    zero, and what remains is

        G      = mean over m of (A_hat^T A_hat)^m E0        the item vectors that are saved
        user   = sum over the history of G_i / sqrt(deg_i), divided by sqrt(history length)
        score  = user . G_j

    which needs only G and the item degrees at serving time. `item_weight` holds 1 / sqrt(deg_i).
    """

    name = "lightgcn"
    family = "graph"

    def __init__(self, label: str = "lightgcn", **p) -> None:
        super().__init__(label=label, **p)
        self.name = label
        self.item_weight: np.ndarray | None = None

    def set_embeddings(self, item_emb: np.ndarray, item_weight: np.ndarray) -> GraphPooled:
        self.item_emb = np.asarray(item_emb, dtype=np.float32)
        self.item_weight = np.asarray(item_weight, dtype=np.float32)
        self.n_items = self.item_emb.shape[0]
        return self

    def fit(self, ds: Dataset, upto: int = 0) -> GraphPooled:
        raise RuntimeError("GraphPooled is trained by reco.train; load an exported artifact instead")

    def user_vectors(self, batch: HistoryBatch) -> np.ndarray:
        assert self.item_emb is not None and self.item_weight is not None
        hist = batch.csr(self.n_items)
        hist.data[:] = 1.0  # the graph is unweighted: an item is in the history or it is not
        n = np.asarray(hist.sum(axis=1)).ravel()
        n[n == 0] = 1.0
        weighted = hist.multiply(self.item_weight[None, :]).tocsr()
        return ((weighted @ self.item_emb) / np.sqrt(n)[:, None]).astype(np.float32)

    def _save(self, path: Path) -> None:
        super()._save(path)
        assert self.item_weight is not None
        np.save(path / "item_weight.npy", self.item_weight)

    def _load(self, path: Path) -> None:
        super()._load(path)
        self.item_weight = np.load(path / "item_weight.npy")
