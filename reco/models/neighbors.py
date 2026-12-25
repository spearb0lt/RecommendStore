"""Item-to-item models: each one produces a sparse item x item weight matrix.

CoPurchase   lift / PMI from same-basket co-occurrence  (complements; "bought together")
ItemKNN      cosine similarity between item interaction vectors, with shrinkage
RP3beta      3-step random walk on the user-item graph with a popularity penalty
EASE         closed-form ridge regression of each item on all the others
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp

from reco.data.store import Dataset
from reco.models.base import ItemToItem, topk_sparse


class CoPurchase(ItemToItem):
    """Items bought together more often than chance.

    Linden, Smith & York (2003), "Amazon.com recommendations: item-to-item collaborative filtering".

    For a pair (i, j):  support = number of baskets containing both
                        lift    = P(i, j) / (P(i) P(j))
                        pmi     = log(lift)
    Pairs below `min_support` are dropped: with tiny counts, lift is dominated by coincidence.
    `score = pmi * support**alpha` rewards pairs that are both surprising and well attested.

    unit="basket" uses one user's same-day purchases as a basket (complement signal).
    unit="user"   uses a user's whole history (looser "customers also bought").
    """

    name = "copurchase"
    default_topk = 50

    def __init__(
        self, unit: str = "basket", min_support: int = 3, alpha: float = 0.5, measure: str = "pmi", **p
    ) -> None:
        super().__init__(unit=unit, min_support=min_support, alpha=alpha, measure=measure, **p)

    def fit(self, ds: Dataset, upto: int = 0) -> CoPurchase:
        self.n_items = ds.n_items
        mat = ds.baskets(upto) if self.params["unit"] == "basket" else ds.matrix(upto)
        n_units = mat.shape[0]
        co = (mat.T @ mat).tocsr().astype(np.float32)  # item x item co-occurrence counts
        co.setdiag(0)
        co.eliminate_zeros()
        freq = np.asarray(mat.sum(axis=0)).ravel().astype(np.float64)  # units containing each item
        coo = co.tocoo()
        keep = coo.data >= float(self.params["min_support"])
        r, c, s = coo.row[keep], coo.col[keep], coo.data[keep].astype(np.float64)
        lift = s * n_units / (freq[r] * freq[c])
        if self.params["measure"] == "lift":
            val = lift
        else:
            val = np.log(lift)
        val = val * np.power(s, float(self.params["alpha"]))
        pos = val > 0
        w = sp.csr_matrix((val[pos], (r[pos], c[pos])), shape=(ds.n_items, ds.n_items), dtype=np.float32)
        self.W = topk_sparse(w, int(self.params["topk"]))
        self.meta.update(
            n_units=int(n_units),
            pairs_kept=int(pos.sum()),
            items_with_neighbors=int((np.diff(self.W.indptr) > 0).sum()),
        )
        return self

    def support(self, ds: Dataset, upto: int = 0) -> sp.csr_matrix:
        """Raw co-occurrence counts, for reporting how well a pair is attested."""
        mat = ds.baskets(upto) if self.params["unit"] == "basket" else ds.matrix(upto)
        co = (mat.T @ mat).tocsr()
        co.setdiag(0)
        co.eliminate_zeros()
        return co


class ItemKNN(ItemToItem):
    """Cosine similarity between item columns, with shrinkage and optional BM25 weighting.

    Sarwar et al. (WWW 2001); Deshpande & Karypis (TOIS 2004).
    sim(i, j) = (x_i . x_j) / (|x_i| |x_j| + shrink)
    Shrinkage pulls similarities based on few co-raters toward zero.
    """

    name = "itemknn"

    def __init__(
        self, shrink: float = 20.0, weighting: str = "bm25", bm25_k1: float = 1.2, bm25_b: float = 0.75, **p
    ):
        super().__init__(shrink=shrink, weighting=weighting, bm25_k1=bm25_k1, bm25_b=bm25_b, **p)

    def fit(self, ds: Dataset, upto: int = 0) -> ItemKNN:
        self.n_items = ds.n_items
        x = ds.matrix(upto).astype(np.float32)  # users x items
        if self.params["weighting"] == "bm25":
            x = _bm25(x, float(self.params["bm25_k1"]), float(self.params["bm25_b"]))
        elif self.params["weighting"] == "tfidf":
            df = np.asarray((x > 0).sum(axis=0)).ravel()
            idf = np.log((x.shape[0] + 1) / (df + 1)).astype(np.float32)
            x = x @ sp.diags(idf)
        x = x.tocsc()
        norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=0)).ravel())
        dot = (x.T @ x).tocoo()
        denom = norms[dot.row] * norms[dot.col] + float(self.params["shrink"])
        sim = sp.csr_matrix((dot.data / denom, (dot.row, dot.col)), shape=dot.shape, dtype=np.float32)
        self.W = topk_sparse(sim, int(self.params["topk"]))
        return self


def _bm25(x: sp.csr_matrix, k1: float, b: float) -> sp.csr_matrix:
    """BM25 weighting of a user x item matrix: rows are 'documents' (users), columns 'terms' (items)."""
    x = x.tocoo()
    n_users = x.shape[0]
    idf = np.log(float(n_users) / (1.0 + np.bincount(x.col, minlength=x.shape[1])))
    row_len = np.bincount(x.row, weights=x.data, minlength=n_users)
    avg_len = row_len.mean() if row_len.mean() > 0 else 1.0
    length_norm = (1.0 - b) + b * row_len / avg_len
    data = x.data * (k1 + 1.0) / (k1 * length_norm[x.row] + x.data) * idf[x.col]
    return sp.csr_matrix((data.astype(np.float32), (x.row, x.col)), shape=x.shape)


class RP3beta(ItemToItem):
    """Random walk item -> user -> item with transition probabilities raised to `alpha`, then each
    target item divided by its popularity to the power `beta`.

    Christoffel, Paudel, Newell & Bernstein (RecSys 2015), "Blockbusters and Wallflowers".
    beta = 0 gives plain P3alpha; larger beta pushes recommendations toward the long tail.
    """

    name = "rp3beta"

    def __init__(self, alpha: float = 0.8, beta: float = 0.4, **p) -> None:
        super().__init__(alpha=alpha, beta=beta, **p)

    def fit(self, ds: Dataset, upto: int = 0) -> RP3beta:
        self.n_items = ds.n_items
        x = ds.matrix(upto).astype(np.float32)  # users x items
        alpha, beta = float(self.params["alpha"]), float(self.params["beta"])
        user_deg = np.asarray(x.sum(axis=1)).ravel()
        item_deg = np.asarray(x.sum(axis=0)).ravel()
        p_ui = sp.diags(_safe_inv(user_deg)) @ x  # user -> item
        p_iu = sp.diags(_safe_inv(item_deg)) @ x.T  # item -> user
        if alpha != 1.0:
            p_ui = p_ui.power(alpha)
            p_iu = p_iu.power(alpha)
        walk = (p_iu @ p_ui).tocsr()  # item -> item
        penalty = np.power(np.maximum(item_deg, 1.0), -beta).astype(np.float32)
        walk = walk @ sp.diags(penalty)
        self.W = topk_sparse(walk, int(self.params["topk"]))
        return self


def _safe_inv(v: np.ndarray) -> np.ndarray:
    out = np.zeros_like(v, dtype=np.float32)
    nz = v > 0
    out[nz] = 1.0 / v[nz]
    return out


class EASE(ItemToItem):
    """Embarrassingly Shallow Autoencoder: B = argmin |X - XB|^2 + l2 |B|^2 with diag(B) = 0.

    Steck (WWW 2019). Closed form:  P = (X^T X + l2 I)^-1,  B = P / (-diag(P)),  diag(B) = 0.

    The Gram matrix is dense, so memory is n_head^2 * 4 bytes. The model is fitted on the
    `n_head` most-interacted items (16,000 items needs about 1 GB) and items outside the head get
    no EASE neighbours; a pipeline that uses EASE should also include a retriever that covers the
    tail.
    """

    name = "ease"
    default_topk = 150

    def __init__(self, l2: float = 300.0, n_head: int = 16000, **p) -> None:
        super().__init__(l2=l2, n_head=n_head, **p)

    def fit(self, ds: Dataset, upto: int = 0) -> EASE:
        self.n_items = ds.n_items
        t0 = time.time()
        counts = ds.item_counts(upto)
        n_head = int(min(self.params["n_head"], (counts > 0).sum()))
        head = np.argsort(-counts, kind="stable")[:n_head]
        x = ds.matrix(upto)[:, head].astype(np.float32)
        gram = np.asarray((x.T @ x).todense(), dtype=np.float32)
        diag = np.diag_indices(n_head)
        gram[diag] += float(self.params["l2"])
        p = np.linalg.inv(gram)
        del gram
        b = p / (-np.diag(p))[None, :]
        b[diag] = 0.0
        del p
        local = topk_sparse(b, int(self.params["topk"]), drop_diagonal=True).tocoo()
        del b
        self.W = sp.csr_matrix(
            (local.data, (head[local.row], head[local.col])), shape=(ds.n_items, ds.n_items), dtype=np.float32
        )
        self.meta.update(n_head=n_head, fit_seconds=round(time.time() - t0, 1))
        return self
