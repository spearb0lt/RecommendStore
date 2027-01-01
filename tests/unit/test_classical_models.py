"""Behavioural tests on the synthetic dataset with planted structure."""

from __future__ import annotations

import numpy as np
import pytest

from reco.data.store import VAL
from reco.eval.evaluator import EvalConfig, evaluate, tie_keys, top_k
from reco.models.base import HistoryBatch, best_k, topk_sparse
from reco.models.neighbors import EASE, CoPurchase, ItemKNN, RP3beta
from reco.models.popularity import CategoryPopular, MostPopular, RandomRecommender, Trending

CFG = EvalConfig(split=VAL, ks=(10, 20), n_boot=20, batch_size=256)


def _ndcg(model, ds) -> float:
    return evaluate(model.fit(ds, upto=0), ds, CFG).metrics["ndcg@10"]["value"]


def test_top_k_orders_by_score_and_breaks_ties_by_a_fixed_key():
    keys = tie_keys(5)
    scores = np.array([[0.1, 0.9, 0.9, -np.inf, 0.5]], dtype=np.float32)
    first, second = (1, 2) if keys[1] < keys[2] else (2, 1)
    np.testing.assert_array_equal(top_k(scores, 3), [[first, second, 4]])
    # no ties: the plain order by score
    rng = np.random.default_rng(0)
    scores = rng.random((50, 400)).astype(np.float32)
    np.testing.assert_array_equal(top_k(scores, 10), np.argsort(-scores, axis=1, kind="stable")[:, :10])


def test_top_k_with_ties_at_the_cut_does_not_depend_on_how_numpy_partitions(monkeypatch):
    rng = np.random.default_rng(1)
    scores = rng.integers(0, 3, (40, 600)).astype(np.float32)  # about 200 items share the best score
    scores[:, :20] = -np.inf
    keys = tie_keys(600)
    expected = np.stack([np.lexsort((keys, -row))[:10] for row in scores])
    np.testing.assert_array_equal(top_k(scores, 10), expected)

    # another machine's argpartition returns a different, equally valid set of tied items
    real = np.argpartition

    def other_machine(a, kth, axis=-1):
        part = real(a[:, ::-1], kth, axis=axis)
        return a.shape[1] - 1 - part

    monkeypatch.setattr(np, "argpartition", other_machine)
    np.testing.assert_array_equal(top_k(scores, 10), expected)


def test_best_k_and_the_neighbour_tables_keep_the_lower_index_of_equal_scores(monkeypatch):
    import scipy.sparse as sp

    rng = np.random.default_rng(3)
    row = rng.integers(0, 4, 300).astype(np.float32)
    index = np.arange(300)
    assert best_k(row, 40).tolist() == index[np.lexsort((index, -row))[:40]].tolist()
    assert best_k(row, 500).tolist() == index[np.lexsort((index, -row))].tolist()
    assert best_k(row, 0).tolist() == []

    counts = rng.integers(0, 4, (60, 60)).astype(np.float32)  # co-occurrence counts tie all the time
    np.fill_diagonal(counts, 9.0)

    def expected(r: int) -> list[int]:
        others = np.delete(index[:60], r)
        others = others[counts[r, others] > 0]
        return others[np.lexsort((others, -counts[r, others]))[:7]].tolist()

    def check():
        for table in (topk_sparse(counts, 7), topk_sparse(sp.csr_matrix(counts), 7)):
            for r in range(60):
                kept = table.indices[table.indptr[r] : table.indptr[r + 1]]
                assert sorted(kept.tolist()) == sorted(expected(r))
        sparse = topk_sparse(sp.csr_matrix(counts), 7)  # this path also stores the row best first
        assert all(
            sparse.indices[sparse.indptr[r] : sparse.indptr[r + 1]].tolist() == expected(r) for r in range(60)
        )

    check()
    real = np.argpartition

    def other_machine(a, kth, axis=-1):  # a different, equally valid set of tied items
        if a.ndim == 1:
            return len(a) - 1 - real(a[::-1], kth)
        return a.shape[1] - 1 - real(a[:, ::-1], kth, axis=axis)

    monkeypatch.setattr(np, "argpartition", other_machine)
    check()


def test_tie_keys_are_distinct_fixed_and_unrelated_to_the_index():
    keys = tie_keys(48_000)
    assert len(np.unique(keys)) == 48_000
    assert keys[:2].tolist() == [16294208416658607535, 10451216379200822465]  # the same on every machine
    # a catalog numbered from most to least popular: the first tenth of the order is spread over it
    first = np.argsort(keys)[:4800]
    assert 0.4 < (first < 24_000).mean() < 0.6
    # an all-tied row: every user gets the same ten items, none of them favoured by a low index
    top = top_k(np.zeros((3, 48_000), dtype=np.float32), 10)
    assert (top == top[0]).all() and top[0].min() > 100


def test_score_shapes_and_empty_history(tiny_ds):
    batch = HistoryBatch(items=[np.array([0, 1], dtype=np.int32), np.array([], dtype=np.int32)])
    for model in (
        MostPopular(),
        Trending(),
        CategoryPopular(),
        RandomRecommender(),
        ItemKNN(),
        RP3beta(),
        CoPurchase(min_support=2),
        EASE(n_head=200, l2=10.0),
    ):
        model.fit(tiny_ds, upto=0)
        scores = model.score(batch)
        assert scores.shape == (2, tiny_ds.n_items), model.name
        assert scores.dtype == np.float32, model.name
        assert np.isfinite(scores).all(), model.name


def test_personalised_models_beat_popularity_which_beats_random(tiny_ds):
    random = _ndcg(RandomRecommender(), tiny_ds)
    popular = _ndcg(MostPopular(), tiny_ds)
    assert popular > random
    for model in (ItemKNN(), RP3beta(), EASE(n_head=240, l2=20.0), CategoryPopular()):
        assert _ndcg(model, tiny_ds) > popular * 1.5, model.name


def test_copurchase_recovers_planted_pairs(tiny_ds):
    model = CoPurchase(min_support=2).fit(tiny_ds, upto=0)
    counts = tiny_ds.item_counts(0)
    checked = 0
    for base in range(0, tiny_ds.n_items, 2):
        if counts[base] < 8:
            continue
        neighbours, _ = model.similar_items(base, k=1)
        assert len(neighbours) == 1 and neighbours[0] == base + 1, f"item {base} -> {neighbours}"
        checked += 1
    assert checked > 20


def test_recency_decay_changes_user_profile(tiny_ds):
    plain = ItemKNN().fit(tiny_ds, upto=0)
    decayed = ItemKNN(recency_decay=0.5).fit(tiny_ds, upto=0)
    batch = HistoryBatch(items=[np.array([0, 2, 4, 200], dtype=np.int32)])
    a, b = plain.score(batch)[0], decayed.score(batch)[0]
    # with decay the last item (200, another taste group) dominates more than without
    group_of_200 = np.arange(200, 240)
    assert b[group_of_200].sum() / b.sum() > a[group_of_200].sum() / a.sum()


def test_save_load_round_trip(tiny_ds, tmp_path):
    batch = HistoryBatch(items=[np.array([3, 5, 9], dtype=np.int32)])
    for model in (
        MostPopular(),
        Trending(half_life_days=10),
        CategoryPopular(),
        ItemKNN(topk=20),
        RP3beta(),
        CoPurchase(min_support=2),
        EASE(n_head=100, l2=5.0),
    ):
        model.fit(tiny_ds, upto=0)
        path = tmp_path / model.name
        model.save(path)
        loaded = type(model).load(path)
        np.testing.assert_allclose(
            loaded.score(batch), model.score(batch), rtol=1e-5, atol=1e-6, err_msg=model.name
        )
        assert loaded.params == model.params


def test_evaluator_excludes_seen_items_and_reports_intervals(tiny_ds):
    model = ItemKNN().fit(tiny_ds, upto=0)
    result = evaluate(model, tiny_ds, CFG)
    m = result.metrics["ndcg@10"]
    assert 0.0 <= m["ci_low"] <= m["value"] <= m["ci_high"] <= 1.0
    assert result.n_users > 50
    assert set(result.slices) & {"history_5_19", "history_20_plus", "history_1_4"}


def test_ranking_never_returns_items_from_the_history(tiny_ds):
    """Even a model that scores a user's own history highest must not get those items ranked."""
    from reco.eval.evaluator import rank_users

    class Echo(MostPopular):
        name = "echo"

        def score(self, batch):
            out = np.zeros((len(batch), self.n_items), dtype=np.float32)
            for row, items in enumerate(batch.items):
                out[row, items] = 1.0
            return out

    model = Echo().fit(tiny_ds, upto=0)
    hist = tiny_ds.histories(0)
    users = np.flatnonzero(hist.lengths() > 0)[:100]
    cfg = EvalConfig(
        split=VAL, max_history=3
    )  # truncated model input; exclusion must still use the full history
    top = rank_users(model, tiny_ds, hist, users, 10, cfg)
    for row, u in enumerate(users):
        assert not set(top[row]) & set(hist.of(u)), f"user {u} was shown an item they already have"
    leaky = rank_users(model, tiny_ds, hist, users, 10, EvalConfig(split=VAL, exclude_seen=False))
    assert any(set(leaky[row]) & set(hist.of(u)) for row, u in enumerate(users))


def test_training_never_sees_the_evaluated_period(tiny_ds):
    """Leak check: fitting with upto=0 must give the same model when later interactions change."""
    import copy

    shuffled = copy.copy(tiny_ds)
    rng = np.random.default_rng(0)
    later = shuffled.split > 0
    item = shuffled.item.copy()
    item[later] = rng.permutation(item[later])
    shuffled.item = item
    for cls in (MostPopular, Trending, ItemKNN, RP3beta):
        a = cls().fit(tiny_ds, upto=0)
        b = cls().fit(shuffled, upto=0)
        batch = HistoryBatch(items=[np.array([1, 2, 3], dtype=np.int32)])
        np.testing.assert_allclose(a.score(batch), b.score(batch), err_msg=cls.__name__)


@pytest.mark.parametrize("k", [1, 5])
def test_similar_items_never_returns_the_item_itself(tiny_ds, k):
    for model in (ItemKNN(), RP3beta()):
        model.fit(tiny_ds, upto=0)
        neighbours, _ = model.similar_items(4, k=k)
        assert 4 not in neighbours
