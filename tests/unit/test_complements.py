"""The complement model, basket-completion tasks, the bundle rule and their Lab document."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from reco.data.store import TEST, TRAIN, VAL
from reco.eval import complements, runner
from reco.eval.zoo import ZOO
from reco.models import Complement, MostPopular, load_model
from reco.models.base import HistoryBatch, Recommender
from reco.serving.bundles import pick_addons


@pytest.fixture(scope="module")
def pair_ds(tiny_ds):
    """The toy data buys (2n, 2n + 1) together. Here the two halves of a pair are different product
    types, so the pairs are complements; items 8 apart in the same parity share a type."""
    n = tiny_ds.n_items
    leaf = (np.arange(n) // 8) * 2 + (np.arange(n) % 2)
    return dataclasses.replace(tiny_ds, item_cat=leaf.astype(np.int32))


@pytest.fixture(scope="module")
def fitted(pair_ds):
    return Complement(min_support=2, dim=16, blend=0.6).fit(pair_ds, TRAIN)


class Oracle(Recommender):
    """Knows the pairing rule of the toy data: the partner of item i is i ^ 1."""

    name = "oracle"
    family = "item-item"  # a score of zero means "no evidence"

    def fit(self, ds, upto=0):
        self.n_items = ds.n_items
        return self

    def score(self, batch):
        out = np.zeros((len(batch), self.n_items), dtype=np.float32)
        for r, items in enumerate(batch.items):
            out[r, np.asarray(items) ^ 1] = 1.0
        return out

    def _save(self, path): ...

    def _load(self, path): ...


# ------------------------------------------------------------------------------------- the model
def test_the_partner_bought_in_the_same_basket_is_the_first_complement(pair_ds, fitted):
    counts = pair_ds.item_counts(TRAIN)
    popular_even = [int(i) for i in np.argsort(-counts) if i % 2 == 0][:20]
    top = [int(fitted.similar_items(i, 1)[0][0]) for i in popular_even]
    assert sum(t == i + 1 for i, t in zip(popular_even, top, strict=True)) >= 18


def test_no_complement_shares_the_product_type_of_its_anchor(pair_ds, fitted):
    w = fitted.W.tocoo()
    assert w.nnz > 0
    assert (pair_ds.item_cat[w.row] != pair_ds.item_cat[w.col]).all()
    assert (w.data > 0).all()
    loose = Complement(min_support=2, dim=16, cross_type=False).fit(pair_ds, TRAIN).W.tocoo()
    assert (pair_ds.item_cat[loose.row] == pair_ds.item_cat[loose.col]).any()


def test_the_embedding_reaches_items_that_have_no_attested_pair(pair_ds):
    direct = Complement(min_support=25, dim=16, blend=1.0, history=0.0).fit(pair_ds, TRAIN)
    blended = Complement(min_support=25, dim=16, blend=0.5, history=0.0).fit(pair_ds, TRAIN)
    only_embedding = Complement(min_support=25, dim=16, blend=0.0, history=0.0).fit(pair_ds, TRAIN)
    assert direct.meta["items_with_vector"] == 0
    assert direct.meta["items_with_neighbors"] == direct.meta["items_with_direct"]
    assert blended.meta["items_with_neighbors"] > direct.meta["items_with_neighbors"]
    assert only_embedding.meta["items_with_neighbors"] == only_embedding.meta["items_with_vector"] > 0
    assert only_embedding.meta["items_with_direct"] == direct.meta["items_with_direct"]
    assert blended.W.max() <= 1.0 + 1e-6


def test_whole_histories_attest_pairs_that_same_day_baskets_do_not(pair_ds):
    same_day = Complement(min_support=25, blend=1.0, history=0.0).fit(pair_ds, TRAIN)
    mixed = Complement(min_support=25, blend=1.0, history=0.5, history_min_support=3).fit(pair_ds, TRAIN)
    whole = Complement(min_support=25, blend=1.0, history=1.0, history_min_support=3).fit(pair_ds, TRAIN)
    assert mixed.meta["items_with_same_day_pair"] == same_day.meta["items_with_direct"]
    assert mixed.meta["items_with_direct"] > same_day.meta["items_with_direct"]
    assert whole.meta["items_with_direct"] == mixed.meta["items_with_direct"]
    for model in (mixed, whole):
        w = model.W.tocoo()
        assert (pair_ds.item_cat[w.row] != pair_ds.item_cat[w.col]).all() and w.data.max() <= 1.0 + 1e-6
    # with history = 1 nothing of the same-day statistic is left: the weights are the history's own
    alone = whole._attested(pair_ds.matrix(TRAIN), pair_ds.item_cat, 3.0)
    assert (abs(whole.W - alone) > 1e-5).nnz == 0


def test_fitting_twice_gives_the_same_matrix_and_it_survives_a_round_trip(pair_ds, fitted, tmp_path):
    again = Complement(min_support=2, dim=16, blend=0.6).fit(pair_ds, TRAIN)
    assert (abs(fitted.W - again.W) > 1e-5).nnz == 0
    fitted.save(tmp_path / "complement")
    loaded = load_model(tmp_path / "complement")
    assert type(loaded) is Complement and loaded.family == "item-item"
    batch = HistoryBatch(items=[np.array([0, 2], dtype=np.int32)])
    np.testing.assert_allclose(loaded.score(batch), fitted.score(batch), rtol=1e-6)


def test_a_cart_is_scored_by_adding_up_its_lines(fitted):
    one = fitted.score(HistoryBatch(items=[np.array([0], dtype=np.int32)]))[0]
    two = fitted.score(HistoryBatch(items=[np.array([2], dtype=np.int32)]))[0]
    both = fitted.score(HistoryBatch(items=[np.array([0, 2], dtype=np.int32)]))[0]
    np.testing.assert_allclose(both, one + two, rtol=1e-5, atol=1e-6)


# ------------------------------------------------------------------------------------- the tasks
def test_a_task_is_a_users_last_basket_in_the_period_with_one_item_removed(pair_ds):
    tasks = complements.basket_tasks(pair_ds, TEST, max_tasks=None)
    assert len(tasks) == tasks.n_baskets > 20
    assert len(np.unique(tasks.users)) == len(tasks)
    m = pair_ds.split == TEST
    for j in range(len(tasks)):
        u = int(tasks.users[j])
        full = set(tasks.carts[j].tolist()) | {int(tasks.target[j])}
        assert int(tasks.target[j]) not in set(tasks.carts[j].tolist()) and len(full) >= 2
        mine = m & (pair_ds.user == u)
        by_basket: dict[int, set[int]] = {}
        for b, i in zip(pair_ds.basket[mine], pair_ds.item[mine], strict=True):
            by_basket.setdefault(int(b), set()).add(int(i))
        multi = {b: s for b, s in by_basket.items() if len(s) >= 2}
        last = max(multi, key=lambda b: pair_ds.ts[mine & (pair_ds.basket == b)].max())
        assert full == multi[last]
        leaves = set(pair_ds.item_cat[tasks.carts[j]].tolist())
        assert bool(tasks.cross[j]) == (int(pair_ds.item_cat[tasks.target[j]]) not in leaves)


def test_tasks_are_reproducible_and_sampling_takes_a_subset(pair_ds):
    a = complements.basket_tasks(pair_ds, VAL, max_tasks=15, seed=3)
    b = complements.basket_tasks(pair_ds, VAL, max_tasks=15, seed=3)
    everyone = complements.basket_tasks(pair_ds, VAL, max_tasks=None, seed=3)
    assert len(a) == 15 and a.n_baskets == len(everyone)
    assert a.users.tolist() == b.users.tolist() and a.target.tolist() == b.target.tolist()
    assert set(a.users.tolist()) <= set(everyone.users.tolist())


# -------------------------------------------------------------------------------- the evaluation
def test_an_oracle_scores_one_and_the_complement_model_beats_popularity(pair_ds, fitted):
    tasks = complements.basket_tasks(pair_ds, TEST, max_tasks=None)
    assert tasks.cross.all()  # every toy basket is a pair of two product types
    oracle = complements.evaluate(Oracle().fit(pair_ds), pair_ds, tasks, "complement")
    assert oracle["cross"]["hit@5"]["value"] == 1.0 and oracle["cross"]["mrr@10"]["value"] == 1.0
    model = complements.evaluate(fitted, pair_ds, tasks, "complement")
    popular = complements.evaluate(MostPopular().fit(pair_ds, TRAIN), pair_ds, tasks, "complement")
    assert model["cross"]["hit@10"]["value"] > popular["cross"]["hit@10"]["value"] + 0.3
    assert (
        model["cross"]["hit@5"]["value"]
        <= model["cross"]["hit@10"]["value"]
        <= model["cross"]["hit@20"]["value"]
    )
    assert model["cross"]["ndcg@10"]["value"] <= model["cross"]["hit@10"]["value"]
    assert 0.0 < model["answered"] <= 1.0 and 0.0 < model["coverage@10"] <= 1.0


def test_the_complement_scope_never_recommends_a_product_type_already_in_the_cart(pair_ds, fitted):
    tasks = complements.basket_tasks(pair_ds, TEST, max_tasks=None)
    popular = MostPopular().fit(pair_ds, TRAIN)
    assert complements.evaluate(popular, pair_ds, tasks, "complement")["other_type_share@10"] == 1.0
    assert complements.evaluate(popular, pair_ds, tasks, "open")["other_type_share@10"] < 1.0
    _, top = complements._ranks(popular, pair_ds, tasks, "open", 10)
    for j in range(len(tasks)):
        assert not set(top[j].tolist()) & set(tasks.carts[j].tolist())


def test_a_same_type_target_cannot_be_found_under_the_complement_scope(tiny_ds):
    # in the unmodified toy data both halves of a pair share a product type
    tasks = complements.basket_tasks(tiny_ds, TEST, max_tasks=None)
    assert not tasks.cross.any()
    oracle = Oracle().fit(tiny_ds)
    assert complements.evaluate(oracle, tiny_ds, tasks, "open")["all"]["hit@5"]["value"] == 1.0
    assert complements.evaluate(oracle, tiny_ds, tasks, "complement")["all"]["hit@20"]["value"] == 0.0


# --------------------------------------------------------------------------------------- bundles
def test_addons_are_distinct_product_types_within_the_price_ceiling():
    leaf = np.array([0, 0, 1, 1, 2, 3])
    price = np.array([10.0, 4.0, 6.0, 5.0, 20.0, 8.0])
    # item 1 shares the anchor's type; 3 repeats the type of 2; 4 breaks the ceiling of 15
    assert pick_addons([1, 2, 3, 4, 5], leaf, price, anchor=0) == [2, 5]
    assert pick_addons([1, 2, 3, 4, 5], leaf, price, anchor=0, ceiling=None) == [2, 4]
    assert pick_addons([4, 2, 5], leaf, price, anchor=0, max_addons=1) == [2]
    assert pick_addons([0, 1], leaf, price, anchor=0) == []
    assert pick_addons([2, 2, 5], leaf, price, anchor=0, ceiling=0.7) == [2]


def test_bundle_evaluation_counts_an_addon_that_was_really_in_the_basket(pair_ds, fitted):
    tasks = complements.basket_tasks(pair_ds, TEST, max_tasks=None)
    oracle = complements.bundle_eval(Oracle().fit(pair_ds), pair_ds, tasks, ceiling=None)
    assert oracle["offered"] == 1.0 and oracle["hit"]["value"] == 1.0 and oracle["mean_addons"] == 1.0
    capped = complements.bundle_eval(fitted, pair_ds, tasks)
    free = complements.bundle_eval(fitted, pair_ds, tasks, ceiling=None)
    assert capped["offered"] <= free["offered"] and free["hit"]["value"] > 0.3
    assert capped["hit"]["value"] <= capped["offered"]
    assert capped["median_price_ratio"] <= complements.ADDON_PRICE_CEILING + 1e-6
    assert 1.0 <= free["mean_addons"] <= complements.MAX_ADDONS


# ---------------------------------------------------------------------------------- the full run
def test_the_run_tunes_on_validation_saves_both_fits_and_builds_the_lab_document(
    pair_ds, tmp_path, monkeypatch
):
    from reco import config

    monkeypatch.setattr(runner, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(runner, "MODEL_TRAIN_DIR", tmp_path / "models_train")
    monkeypatch.setattr(runner, "EVAL_DIR", tmp_path / "eval")
    monkeypatch.setattr(runner, "LAB_DIR", tmp_path / "lab")
    monkeypatch.setattr(config, "CONFIGS", tmp_path / "configs")
    monkeypatch.setitem(ZOO["complement"].defaults, "dim", 16)
    monkeypatch.setitem(ZOO["complement"].space, "dim", lambda rng: 16)
    for split_dir, upto in ((tmp_path / "models_train", TRAIN), (tmp_path / "models", VAL)):
        popular = MostPopular().fit(pair_ds, upto)
        popular.name = "popular"
        popular.save(split_dir / "popular")

    result = complements.run(pair_ds, trials=3, max_tasks=None)
    assert len(result["tuning"]["history"]) == 3
    best = max(result["tuning"]["history"], key=lambda h: h["value"])
    assert result["tuning"]["best"]["value"] == best["value"]
    train_fit = load_model(tmp_path / "models_train" / "complement")
    served = load_model(tmp_path / "models" / "complement")
    assert served.meta["n_units"] > train_fit.meta["n_units"]  # the served model also saw validation
    assert (tmp_path / "configs" / "models" / "complement.yaml").exists()
    assert set(result["test"]) == {"complement", "popular"} and "rp3beta" in result["missing"]["test"]
    got = result["test"]["complement"]["complement"]["cross"]["hit@10"]["value"]
    assert got > result["test"]["popular"]["complement"]["cross"]["hit@10"]["value"]

    raw, doc_path = complements.write(result)
    assert raw.parent == tmp_path / "eval" and doc_path.parent == tmp_path / "lab"
    doc = complements.lab_doc(result)
    assert doc["kind"] == "complements" and doc["data"]["summary"]
    for section in doc["data"]["sections"]:
        for block in section["blocks"]:
            if block["type"] == "table":
                keys = {c["key"] for c in block["columns"]}
                assert block["rows"] and all(keys <= set(row) for row in block["rows"])
