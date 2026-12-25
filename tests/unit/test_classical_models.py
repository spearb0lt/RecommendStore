"""Behavioural tests on the synthetic dataset with planted structure."""

from __future__ import annotations

import numpy as np
import pytest

from reco.data.store import VAL
from reco.eval.evaluator import EvalConfig, evaluate, top_k
from reco.models.base import HistoryBatch
from reco.models.neighbors import EASE, CoPurchase, ItemKNN, RP3beta
from reco.models.popularity import CategoryPopular, MostPopular, RandomRecommender, Trending

CFG = EvalConfig(split=VAL, ks=(10, 20), n_boot=20, batch_size=256)


def _ndcg(model, ds) -> float:
    return evaluate(model.fit(ds, upto=0), ds, CFG).metrics["ndcg@10"]["value"]


def test_top_k_orders_and_breaks_ties_by_index():
    scores = np.array([[0.1, 0.9, 0.9, -np.inf, 0.5]], dtype=np.float32)
    np.testing.assert_array_equal(top_k(scores, 3), [[1, 2, 4]])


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
