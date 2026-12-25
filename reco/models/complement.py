"""The complement model: what goes *with* an item, as opposed to what could replace it.

Three signals are blended. A basket is one shopper's purchases on one day.

direct     PMI of the pair, weighted by its support, for pairs seen in at least `min_support`
           baskets. Precise, but silent about every pair below the threshold.
history    The same statistic counted over whole purchase histories instead of single days
           ("customers who bought this also bought"). Looser, and far better attested: most
           shoppers buy a thing and its accessory on different days.
embedding  Cosine similarity of item vectors obtained from a truncated SVD of the shifted positive
           PMI matrix of all basket pairs. Levy & Goldberg (NeurIPS 2014) show that skip-gram with
           negative sampling (the training rule of item2vec, Barkan & Koenigstein 2016) implicitly
           factorises this matrix, so this is the closed-form counterpart of an embedding trained
           on same-basket item pairs: no sampling, no learning rate, deterministic. It gives a
           score to pairs that were bought together rarely or never but share basket neighbours.

A complement is not another one of the same thing (McAuley, Pandey & Leskovec, KDD 2015): with
`cross_type` on, a pair from the same leaf category is dropped from every signal.

The result is one sparse item x item matrix, so serving is the same row lookup as the other
item-to-item models and a cart is scored by summing the rows of its lines.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

from reco.data.store import Dataset
from reco.models.base import ItemToItem, topk_sparse


def basket_cooccurrence(baskets: sp.csr_matrix) -> tuple[sp.coo_matrix, np.ndarray]:
    """Pair counts (diagonal removed) and the number of baskets containing each item."""
    co = (baskets.T @ baskets).tocsr().astype(np.float64)
    co.setdiag(0)
    co.eliminate_zeros()
    freq = np.asarray(baskets.sum(axis=0)).ravel().astype(np.float64)
    return co.tocoo(), freq


def sppmi_vectors(
    rows: np.ndarray, cols: np.ndarray, pmi: np.ndarray, n_items: int, dim: int, shift: float, seed: int = 0
) -> np.ndarray:
    """Unit-length item vectors from a rank-`dim` SVD of max(PMI - log(shift), 0).

    Items that appear in no kept pair get a zero vector.
    """
    val = pmi - np.log(max(float(shift), 1.0))
    keep = val > 0
    m = sp.csr_matrix((val[keep], (rows[keep], cols[keep])), shape=(n_items, n_items), dtype=np.float64)
    dim = int(min(dim, max(1, min(m.shape) - 2), max(1, m.nnz)))
    if m.nnz == 0:
        return np.zeros((n_items, dim), dtype=np.float32)
    v0 = np.random.default_rng(seed).standard_normal(n_items)  # fixed start: same vectors every run
    u, s, _ = svds(m, k=dim, v0=v0)
    vec = u * np.sqrt(np.maximum(s, 0.0))[None, :]
    norm = np.linalg.norm(vec, axis=1, keepdims=True)
    return np.where(norm > 1e-9, vec / np.maximum(norm, 1e-9), 0.0).astype(np.float32)


def cosine_neighbours(
    vec: np.ndarray, k: int, leaf: np.ndarray | None = None, chunk: int = 1024
) -> sp.csr_matrix:
    """Top-k positive cosine neighbours per item. With `leaf`, items of the same leaf are left out."""
    n = vec.shape[0]
    has = np.abs(vec).sum(axis=1) > 0
    k = int(min(k, n - 1))
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    for start in range(0, n, chunk):
        idx = np.arange(start, min(n, start + chunk))
        sim = vec[idx] @ vec.T
        sim[np.arange(len(idx)), idx] = -np.inf
        sim[:, ~has] = -np.inf
        if leaf is not None:
            sim[leaf[idx][:, None] == leaf[None, :]] = -np.inf
        top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        val = np.take_along_axis(sim, top, axis=1)
        ok = np.isfinite(val) & (val > 0) & has[idx][:, None]
        rows.append(np.repeat(idx, k)[ok.ravel()])
        cols.append(top.ravel()[ok.ravel()])
        vals.append(val.ravel()[ok.ravel()])
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n), dtype=np.float32
    )


def _row_max_normalise(m: sp.csr_matrix) -> sp.csr_matrix:
    """Scale every row to a maximum of 1, so each cart line votes with the same weight."""
    m = m.tocsr().astype(np.float32)
    if m.nnz == 0:
        return m
    peak = np.asarray(m.max(axis=1).todense()).ravel()
    scale = np.where(peak > 0, 1.0 / np.maximum(peak, 1e-12), 0.0).astype(np.float32)
    return (sp.diags(scale) @ m).tocsr()


class Complement(ItemToItem):
    """Basket PMI, whole-history PMI and a basket-pair embedding; same product type removed.

    `history` is the share of the co-occurrence evidence taken from whole histories (0 = same-day
    baskets only). `blend` weighs that evidence against the embedding: blend = 1 is co-occurrence
    alone (CoPurchase with the product-type rule), blend = 0 the embedding alone.
    """

    name = "complement"
    default_topk = 60

    def __init__(
        self,
        min_support: int = 3,
        alpha: float = 0.5,
        dim: int = 64,
        shift: float = 1.0,
        blend: float = 0.6,
        history: float = 0.5,
        history_min_support: int = 5,
        emb_topk: int = 60,
        cross_type: bool = True,
        **p,
    ) -> None:
        super().__init__(
            min_support=min_support,
            alpha=alpha,
            dim=dim,
            shift=shift,
            blend=blend,
            history=history,
            history_min_support=history_min_support,
            emb_topk=emb_topk,
            cross_type=cross_type,
            **p,
        )

    def fit(self, ds: Dataset, upto: int = 0) -> Complement:
        p = self.params
        self.n_items = ds.n_items
        baskets = ds.baskets(upto)
        n_units = baskets.shape[0]
        coo, freq = basket_cooccurrence(baskets)
        r, c, s = coo.row, coo.col, coo.data
        leaf = np.asarray(ds.item_cat)
        if p["cross_type"]:
            other = leaf[r] != leaf[c]
            r, c, s = r[other], c[other], s[other]
        pmi = np.log(s * n_units / (freq[r] * freq[c]))
        blend = float(np.clip(p["blend"], 0.0, 1.0))
        shape = (ds.n_items, ds.n_items)

        attested = (s >= float(p["min_support"])) & (pmi > 0)
        direct = sp.csr_matrix(
            (pmi[attested] * np.power(s[attested], float(p["alpha"])), (r[attested], c[attested])),
            shape=shape,
            dtype=np.float32,
        )
        direct = _row_max_normalise(topk_sparse(direct, int(p["topk"])))
        n_same_day = int((np.diff(direct.indptr) > 0).sum())

        share = float(np.clip(p.get("history", 0.0), 0.0, 1.0))
        if share > 0.0:
            whole = self._attested(ds.matrix(upto), leaf, float(p["history_min_support"]))
            direct = ((1.0 - share) * direct + share * whole).tocsr()

        if blend < 1.0:
            vec = sppmi_vectors(r, c, pmi, ds.n_items, int(p["dim"]), float(p["shift"]))
            near = cosine_neighbours(vec, int(p["emb_topk"]), leaf if p["cross_type"] else None)
            n_vec = int((np.abs(vec).sum(axis=1) > 0).sum())
        else:
            near = sp.csr_matrix(shape, dtype=np.float32)
            n_vec = 0

        self.W = topk_sparse((blend * direct + (1.0 - blend) * near).tocsr(), int(p["topk"]))
        self.meta.update(
            n_units=int(n_units),
            pairs_seen=int(len(s) // 2),
            pairs_attested=int(attested.sum() // 2),
            items_with_same_day_pair=n_same_day,
            items_with_direct=int((np.diff(direct.indptr) > 0).sum()),
            items_with_vector=n_vec,
            items_with_neighbors=int((np.diff(self.W.indptr) > 0).sum()),
        )
        return self

    def _attested(self, units: sp.csr_matrix, leaf: np.ndarray, min_support: float) -> sp.csr_matrix:
        """Row-normalised PMI x support**alpha over the pairs seen in at least `min_support` units."""
        p = self.params
        coo, freq = basket_cooccurrence(units)
        keep = coo.data >= min_support  # cut first: whole histories give hundreds of millions of pairs
        r, c, s = coo.row[keep], coo.col[keep], coo.data[keep]
        if p["cross_type"]:
            other = leaf[r] != leaf[c]
            r, c, s = r[other], c[other], s[other]
        pmi = np.log(s * units.shape[0] / (freq[r] * freq[c]))
        pos = pmi > 0
        m = sp.csr_matrix(
            (pmi[pos] * np.power(s[pos], float(p["alpha"])), (r[pos], c[pos])),
            shape=(units.shape[1], units.shape[1]),
            dtype=np.float32,
        )
        return _row_max_normalise(topk_sparse(m, int(p["topk"])))
