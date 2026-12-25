"""The multi-task network behind the engine's ranker interface: what it ranks by, how it pads a
history, what its explanation means, and its place in a policy. The network is a NumPy stand-in
here; the round trip through a real ONNX file is in the test marked `train`."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from reco.models import load_model
from reco.models.base import HistoryBatch
from reco.rank.multitask import (
    STORE_CATEGORICAL,
    STORE_DENSE,
    MultiTaskScorer,
    StoreItems,
    store_features,
    store_spec,
)
from reco.rank.multitask_ranker import LABELS, MultiTaskRanker

C = len(STORE_CATEGORICAL)
DENSE = {name: C + j for j, name in enumerate(STORE_DENSE)}


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class FakeScorer(MultiTaskScorer):
    """Known funnel: click rises with popularity and with the history's share of the department,
    purchase falls with price. Rating and everything else are ignored."""

    def _run(self, x: np.ndarray) -> np.ndarray:
        x = np.array(x, dtype=np.float64, ndmin=2)
        click = _sigmoid(-1.0 + 0.8 * x[:, DENSE["log_popularity"]] + 2.0 * x[:, DENSE["category_share"]])
        cart = np.full(len(x), 0.4)
        buy = _sigmoid(2.0 - 0.5 * x[:, DENSE["log_price"]])
        cond = np.stack([click, cart, buy], axis=1)
        return np.concatenate([np.cumprod(cond, axis=1), cond], axis=1).astype(np.float32)


def _items(n: int = 300, seed: int = 0) -> StoreItems:
    rng = np.random.default_rng(seed)
    cat_l1 = np.arange(n) % 6
    return StoreItems.from_catalog(
        SimpleNamespace(
            pop=np.floor(rng.pareto(1.2, n) * 20.0) + 1.0,
            price=np.exp(rng.normal(3.0, 0.8, n)),
            cat=cat_l1 * 4 + (np.arange(n) // 6) % 4,
            cat_l1=cat_l1,
            rating=rng.normal(size=n),
        )
    )


def _ranker(items: StoreItems, simulated: bool = True, **params) -> MultiTaskRanker:
    scorer = FakeScorer(store_spec(items, source="sim", simulated=simulated), b"", items)
    return MultiTaskRanker.from_scorer(scorer, **params)


@pytest.fixture(scope="module")
def items() -> StoreItems:
    return _items()


def test_it_ranks_by_the_objective_stage_at_one_fixed_slot(items):
    ranker = _ranker(items)
    assert ranker.simulated and ranker.meta["trained_on"] == "simulated" and ranker.n_items == 300
    history, cands = np.array([6, 12, 18, 7]), np.arange(40, 80)
    stages = ranker.stages(history, cands)
    assert list(stages) == ["click", "cart", "purchase"]
    assert (stages["purchase"] <= stages["cart"]).all() and (stages["cart"] <= stages["click"]).all()
    np.testing.assert_array_equal(ranker.rank(history, cands, {"ignored": None}), stages["purchase"])
    np.testing.assert_array_equal(_ranker(items, objective="click").rank(history, cands), stages["click"])
    assert ranker.rank(history, np.empty(0, dtype=np.int64)).shape == (0,)
    with pytest.raises(ValueError, match="objective"):
        _ranker(items, objective="refund")
    # the slot is a constant, so it cannot reorder the list
    X = ranker._features(history, cands)
    assert (X[:, STORE_CATEGORICAL.index("position")] == 1).all()


def test_the_history_is_cut_and_padded_to_the_width_the_model_was_trained_with(items):
    ranker = _ranker(items, history_len=5)
    cands = np.arange(100, 110)
    short = ranker._history(np.array([3, 4]))
    np.testing.assert_array_equal(short, [-1, -1, -1, 3, 4])
    np.testing.assert_array_equal(ranker._history(np.arange(9)), [4, 5, 6, 7, 8])
    np.testing.assert_array_equal(ranker._history(np.empty(0)), [-1] * 5)
    X = ranker._features(np.array([3, 4]), cands)
    assert X[:, DENSE["history_len"]] == pytest.approx(2 / 5) and (X[:, DENSE["new_visitor"]] == 0).all()
    np.testing.assert_array_equal(X, store_features(items, short, cands, 0))
    # only the latest five items count
    np.testing.assert_array_equal(
        ranker.rank(np.arange(9), cands), ranker.rank(np.array([4, 5, 6, 7, 8]), cands)
    )
    # no history at all still scores (new visitor)
    assert np.isfinite(ranker.rank(np.empty(0, dtype=np.int64), cands)).all()


def test_the_explanation_is_the_change_against_the_average_candidate(items):
    ranker = _ranker(items)
    history, cands = np.array([6, 12, 18, 7]), np.arange(40, 70)
    explained = ranker.explain(history, cands, None, top=4)
    assert len(explained) == len(cands) and all(len(e) <= 4 for e in explained)
    assert all({"feature", "value", "contribution"} == set(c) for e in explained for c in e)
    named = {c["feature"] for e in explained for c in e}
    # the stand-in reads popularity, department share and price; rating moves nothing
    assert LABELS["log_popularity"] in named and LABELS["log_price"] in named
    assert LABELS["rating"] not in named and all(c["contribution"] != 0 for e in explained for c in e)
    X = ranker._features(history, cands)
    pop, price = X[:, DENSE["log_popularity"]], X[:, DENSE["log_price"]]
    for row, entry in enumerate(explained):
        by = {c["feature"]: c["contribution"] for c in entry}
        if LABELS["log_popularity"] in by:  # more popular than the list's average pushes it up
            assert np.sign(by[LABELS["log_popularity"]]) == np.sign(pop[row] - pop.mean())
        if LABELS["log_price"] in by:  # dearer than the list's average pushes it down
            assert np.sign(by[LABELS["log_price"]]) == -np.sign(price[row] - price.mean())
    # one candidate has no list to be compared with; none has nothing to explain
    assert ranker.explain(history, cands[:1]) == [[]] and ranker.explain(history, cands[:0]) == []


def test_score_gives_every_item_the_number_rank_gives_it(items):
    ranker = _ranker(items)
    batch = HistoryBatch(items=[np.array([6, 12, 18, 7], dtype=np.int32), np.empty(0, dtype=np.int32)])
    scores = ranker.score(batch)
    assert scores.shape == (2, 300) and scores.dtype == np.float32
    everything = np.arange(300)
    for row, history in enumerate(batch.items):
        np.testing.assert_allclose(scores[row], ranker.rank(history, everything), rtol=1e-6)
    with pytest.raises(NotImplementedError):
        ranker.fit(None)


def test_engine_ranks_a_policy_with_it_and_says_the_policy_is_simulated(tiny_catalog, tiny_models):
    from reco.serving.engine import Engine, ModelStore, RecContext
    from reco.serving.policy import PolicySpec, RetrieverSpec, load_policies

    table = StoreItems.from_catalog(
        SimpleNamespace(
            pop=np.expm1(tiny_catalog.popularity),
            price=tiny_catalog.price,
            cat=tiny_catalog.cat,
            cat_l1=tiny_catalog.cat_l1,
            rating=np.nan_to_num(tiny_catalog.rating),
        )
    )
    store = ModelStore(root=Path("does-not-exist"))
    for name, model in tiny_models.loaded().items():
        store.put(name, model)
    ranker = _ranker(table)
    store.put("multitask", ranker)
    book = load_policies()
    shipped = book.get("addons_multitask")
    assert shipped.ranker == "multitask" and shipped.trained_on == "simulated"
    assert all(policy != "addons_multitask" for policy in book.defaults.values())  # never a default
    book.policies["t_mt"] = PolicySpec(
        id="t_mt", name="multi-task", family="pipeline", description="", ranker="multitask",
        retrievers=(RetrieverSpec("copurchase", 1.0, 120), RetrieverSpec("rp3beta", 0.5, 120)),
        fallback="popular", trained_on="simulated",
    )  # fmt: skip
    book.policies["t_plain"] = dataclasses.replace(book.policies["t_mt"], id="t_plain", ranker=None)
    engine = Engine(tiny_catalog, book, store)

    cart = [5, 9, 14]
    ctx = RecContext(surface="home_for_you", policy_id="t_mt", history=cart, seed=3, trace=True)
    slate = engine.recommend(ctx)
    assert slate.policy.id == "t_mt" and slate.simulated_training_data and slate.items
    assert not slate.fallback_used  # every pool item below went through the ranker
    assert (np.diff(slate.pool_scores) <= 1e-9).all() and all(0 < p <= 1 for p in slate.propensities)
    # the pool carries the network's purchase probabilities for exactly those items
    np.testing.assert_allclose(
        slate.pool_scores, ranker.rank(np.asarray(cart), np.asarray(slate.pool_ids)), rtol=1e-6
    )
    for trace in slate.traces:
        names = [(s["stage"], s["name"]) for s in trace["stages"]]
        assert ("ranking", "multitask (learned ranker)") in names
    assert any(t["contributions"] for t in slate.traces)

    plain = engine.recommend(dataclasses.replace(ctx, policy_id="t_plain"))
    assert plain.pool_ids != slate.pool_ids  # the ranker chose and ordered the pool differently
    assert all(t["contributions"] == [] for t in plain.traces)

    # the ranker's artifact missing: the same policy serves in retrieval order
    bare = ModelStore(root=Path("does-not-exist"))
    for name, model in tiny_models.loaded().items():
        bare.put(name, model)
    without = Engine(tiny_catalog, book, bare).recommend(ctx)
    assert without.pool_ids == plain.pool_ids


@pytest.mark.train
def test_a_published_model_loads_by_class_name_and_scores_through_onnx(items, tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    width = C + len(STORE_DENSE)
    w = np.zeros((width, 6), dtype=np.float32)
    w[DENSE["log_popularity"], :] = 0.5
    w[DENSE["log_price"], 2] = -0.3
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w"], ["z"]),
            helper.make_node("Sigmoid", ["z"], ["probs"]),
        ],
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", width])],
        [helper.make_tensor_value_info("probs", TensorProto.FLOAT, ["n", 6])],
        [helper.make_tensor("w", TensorProto.FLOAT, w.shape, w.ravel().tolist())],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    scorer = MultiTaskScorer(store_spec(items, "sim", True), model.SerializeToString(), items)
    ranker = MultiTaskRanker.from_scorer(scorer, objective="purchase", history_len=7)
    ranker.save(tmp_path / "multitask")

    loaded = load_model(tmp_path / "multitask")
    assert isinstance(loaded, MultiTaskRanker) and loaded.simulated and loaded.n_items == 300
    assert loaded.params == {"objective": "purchase", "position": 0, "history_len": 7}
    assert loaded.meta["trained_on"] == "simulated" and loaded.meta["tasks"] == ["click", "cart", "purchase"]
    history, cands = np.array([1, 2, 3]), np.arange(20, 50)
    X = store_features(items, loaded._history(history), cands, 0)
    expected = _sigmoid(X.astype(np.float64) @ w.astype(np.float64))[:, 2]
    np.testing.assert_allclose(loaded.rank(history, cands), expected, rtol=1e-5, atol=1e-6)
    assert loaded.bind({}) is loaded and loaded._lookup is not None
