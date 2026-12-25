"""Exporters: the two cheap artifacts most models reduce to (PLAN.md section 7.2).

    item-to-item top-K table   for each item, its K best neighbours under a model; served as a sparse
                               row lookup by `PrecomputedItemToItem`, with no model code at all
    FAISS index                over a model's item embeddings; exact (flat) and approximate (HNSW)

The table is what lets a small host serve "similar items" from a sequential or two-tower model
without loading ONNX Runtime graphs. The index is the path to catalogs much larger than this one: at
48,000 items an exact NumPy product is already fast, and the export measures that instead of assuming
it (recall of the approximate index against the exact one, and time per query for all three).
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from reco import config
from reco.models import PrecomputedItemToItem, load_model
from reco.models.base import HistoryBatch, Recommender

MODEL_DIR = config.ARTIFACTS / "models"
INDEX_DIR = config.ARTIFACTS / "indexes"


def topk_table(model: Recommender, k: int = 100, batch_size: int = 512) -> sp.csr_matrix:
    """For every item, the k items the model scores highest given that item alone as the history.

    Row i holds the neighbours of item i with their scores shifted to be positive (the served model
    treats zero as "no evidence"), so the order inside a row is the model's order.
    """
    n = model.n_items
    k = min(k, n - 1)
    indptr = np.zeros(n + 1, dtype=np.int64)
    cols = np.empty((n, k), dtype=np.int32)
    vals = np.empty((n, k), dtype=np.float32)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        batch = HistoryBatch(items=[np.array([i], dtype=np.int32) for i in range(start, stop)])
        scores = np.array(model.score(batch), dtype=np.float32, copy=True)
        scores[~np.isfinite(scores)] = -np.inf
        scores[np.arange(stop - start), np.arange(start, stop)] = -np.inf
        part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        part_vals = np.take_along_axis(scores, part, axis=1)
        order = np.lexsort((part, -part_vals), axis=1)
        top = np.take_along_axis(part, order, axis=1)
        top_vals = np.take_along_axis(part_vals, order, axis=1)
        # argpartition cuts arbitrarily through a tie at the k-th score; redo those rows so that the
        # lower item index wins, as everywhere else
        kth = top_vals[:, -1]
        for row in np.flatnonzero((scores >= kth[:, None]).sum(axis=1) > k):
            cand = np.flatnonzero(scores[row] >= kth[row])
            keep = cand[np.lexsort((cand, -scores[row, cand]))[:k]]
            top[row], top_vals[row] = keep, scores[row, keep]
        # rescale each row to (0, 1]: best neighbour 1, and nothing at or below zero
        lo = top_vals[:, -1:]
        span = np.maximum(top_vals[:, :1] - lo, 1e-12)
        scaled = (top_vals - lo) / span * 0.99 + 0.01
        scaled[~np.isfinite(top_vals)] = 0.0
        cols[start:stop] = top
        vals[start:stop] = scaled
    indptr[1:] = np.arange(1, n + 1) * k
    table = sp.csr_matrix((vals.ravel(), cols.ravel(), indptr), shape=(n, n), dtype=np.float32)
    table.eliminate_zeros()
    return table


def export_topk(name: str, k: int = 100, root: Path | None = None) -> dict[str, Any]:
    """Save `<name>_i2i`: the model's neighbours as a table any deployment can serve."""
    root = Path(root or MODEL_DIR)
    source = load_model(root / name)
    t0 = time.time()
    table = topk_table(source, k=k)
    out = PrecomputedItemToItem(label=f"{name}_i2i", family="item-item", topk=k)
    out.W = table
    out.n_items = source.n_items
    out.meta.update(
        source=name,
        trained_upto=source.meta.get("trained_upto"),
        dataset_version=source.meta.get("dataset_version"),
        description=f"Top-{k} neighbours of every item under {name}, precomputed.",
        paper=source.meta.get("paper"),
    )
    out.save(root / f"{name}_i2i")
    size = sum(f.stat().st_size for f in (root / f"{name}_i2i").glob("*")) / 1e6
    return {
        "model": f"{name}_i2i",
        "k": k,
        "nnz": int(table.nnz),
        "seconds": round(time.time() - t0, 1),
        "mb": round(size, 1),
    }


def _unit(emb: np.ndarray) -> np.ndarray:
    emb = np.ascontiguousarray(emb, dtype=np.float32)
    return emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)


def export_faiss(
    name: str,
    root: Path | None = None,
    out_dir: Path | None = None,
    n_queries: int = 2000,
    k: int = 50,
    hnsw_m: int = 32,
    ef_search: int = 64,
    seed: int = 0,
) -> dict[str, Any]:
    """Build a flat and an HNSW inner-product index over a model's item embeddings and measure them."""
    import faiss

    root, out_dir = Path(root or MODEL_DIR), Path(out_dir or INDEX_DIR)
    model = load_model(root / name)
    emb = getattr(model, "item_emb", None)
    if emb is None:
        raise ValueError(f"{name} has no item embedding matrix to index")
    cosine = bool(model.params.get("l2_normalize"))
    vectors = _unit(emb) if cosine else np.ascontiguousarray(emb, dtype=np.float32)
    n, d = vectors.shape
    k = min(k, n)

    flat = faiss.IndexFlatIP(d)
    flat.add(vectors)
    hnsw = faiss.IndexHNSWFlat(d, hnsw_m, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 200
    t0 = time.time()
    hnsw.add(vectors)
    build_s = time.time() - t0
    hnsw.hnsw.efSearch = ef_search

    rng = np.random.default_rng(seed)
    queries = vectors[rng.choice(n, min(n_queries, n), replace=False)]

    def timed(fn) -> tuple[np.ndarray, float]:
        fn(queries[:8])  # warm up
        t = time.perf_counter()
        ids = fn(queries)
        return ids, (time.perf_counter() - t) / len(queries) * 1000.0

    def numpy_search(q: np.ndarray) -> np.ndarray:
        scores = q @ vectors.T
        part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        return np.take_along_axis(part, np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1), axis=1)

    exact, ms_numpy = timed(numpy_search)
    flat_ids, ms_flat = timed(lambda q: flat.search(q, k)[1])
    hnsw_ids, ms_hnsw = timed(lambda q: hnsw.search(q, k)[1])

    def recall(found: np.ndarray, at: int) -> float:
        return float(
            np.mean([len(np.intersect1d(found[i, :at], exact[i, :at])) / at for i in range(len(exact))])
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(flat, str(out_dir / f"{name}.flat.faiss"))
    faiss.write_index(hnsw, str(out_dir / f"{name}.hnsw.faiss"))
    report = {
        "model": name,
        "n_items": int(n),
        "dim": int(d),
        "metric": "cosine" if cosine else "inner product",
        "queries": len(queries),
        "k": int(k),
        "ms_per_query": {
            "numpy": round(ms_numpy, 4),
            "faiss_flat": round(ms_flat, 4),
            "faiss_hnsw": round(ms_hnsw, 4),
        },
        "recall_vs_exact": {
            "faiss_flat@10": round(recall(flat_ids, min(10, k)), 4),
            "faiss_hnsw@10": round(recall(hnsw_ids, min(10, k)), 4),
            f"faiss_hnsw@{k}": round(recall(hnsw_ids, k), 4),
        },
        "hnsw": {
            "M": hnsw_m,
            "efConstruction": 200,
            "efSearch": ef_search,
            "build_seconds": round(build_s, 2),
        },
        "mb": {
            "flat": round((out_dir / f"{name}.flat.faiss").stat().st_size / 1e6, 1),
            "hnsw": round((out_dir / f"{name}.hnsw.faiss").stat().st_size / 1e6, 1),
        },
        "note": "queries are processed as one batch; a single online query costs more per query than this",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (out_dir / f"{name}.json").write_text(json.dumps(report, indent=2))
    return report


def embedding_models(root: Path | None = None) -> list[str]:
    """Saved models that carry an item embedding matrix."""
    root = Path(root or MODEL_DIR)
    return sorted(p.parent.name for p in root.glob("*/item_emb.npy"))
