"""Exporters: top-K neighbour tables and FAISS indexes."""

from __future__ import annotations

import numpy as np
import pytest

from reco.models import PrecomputedItemToItem, load_model
from reco.models.base import HistoryBatch
from reco.models.latent import PooledEmbedding
from reco.serving import export


def test_topk_table_keeps_the_models_neighbour_order(tiny_models, tmp_path):
    knn = tiny_models.get("itemknn")
    knn.save(tmp_path / "itemknn")
    report = export.export_topk("itemknn", k=10, root=tmp_path)
    assert report["model"] == "itemknn_i2i" and report["nnz"] > 0
    table = load_model(tmp_path / "itemknn_i2i")
    assert isinstance(table, PrecomputedItemToItem) and table.name == "itemknn_i2i"
    assert table.meta["source"] == "itemknn" and table.family == "item-item"
    for item in (0, 17, 101):
        direct = knn.score(HistoryBatch(items=[np.array([item], dtype=np.int32)]))[0].astype(np.float64)
        direct[item] = -np.inf
        want = np.lexsort((np.arange(len(direct)), -direct))[:10]
        ids, weights = table.similar_items(item, k=10)
        positive = direct[want] > 0  # the table only promises the order of items the model has evidence for
        assert ids[: positive.sum()].tolist() == want[positive].tolist()
        assert item not in ids and (np.diff(weights) <= 1e-7).all() and weights[0] == pytest.approx(1.0)
        assert (table.W[item].toarray() >= 0).all() and table.W[item].nnz <= 10
    # served like any item-to-item model
    scores = table.score(HistoryBatch(items=[np.array([0, 17], dtype=np.int32)]))
    assert scores.shape == (1, knn.n_items) and scores.max() > 0


def test_faiss_export_is_exact_when_flat_and_close_when_approximate(tmp_path):
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(20, 24))
    emb = (centres[rng.integers(0, 20, 3000)] + 0.3 * rng.normal(size=(3000, 24))).astype(np.float32)
    PooledEmbedding(label="toy", l2_normalize=True).set_embeddings(emb).save(tmp_path / "toy")
    assert export.embedding_models(tmp_path) == ["toy"]
    report = export.export_faiss("toy", root=tmp_path, out_dir=tmp_path / "idx", n_queries=200, k=20)
    assert report["metric"] == "cosine" and report["n_items"] == 3000 and report["dim"] == 24
    assert report["recall_vs_exact"]["faiss_flat@10"] == 1.0
    assert report["recall_vs_exact"]["faiss_hnsw@10"] > 0.9
    assert all(v > 0 for v in report["ms_per_query"].values())

    import faiss

    flat = faiss.read_index(str(tmp_path / "idx" / "toy.flat.faiss"))
    unit = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    _, ids = flat.search(unit[:5], 3)
    assert ids[:, 0].tolist() == [0, 1, 2, 3, 4]  # each item's nearest neighbour is itself
    assert (tmp_path / "idx" / "toy.json").is_file() and (tmp_path / "idx" / "toy.hnsw.faiss").is_file()


def test_faiss_export_refuses_a_model_without_embeddings(tiny_models, tmp_path):
    tiny_models.get("popular").save(tmp_path / "popular")
    with pytest.raises(ValueError, match="no item embedding"):
        export.export_faiss("popular", root=tmp_path, out_dir=tmp_path / "idx")
