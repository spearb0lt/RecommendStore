"""The ranking stage: candidate rules, leak-free features, the learned ranker, and its place in the engine."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from reco.data.store import TEST, TRAIN, VAL
from reco.eval.evaluator import EvalConfig, evaluate
from reco.models import load_model
from reco.models.base import HistoryBatch
from reco.rank import candidates as C
from reco.rank import features as F
from reco.rank.ltr import LTRRanker
from reco.rank.train import collect, fit_ranker, label_users, refit_all

SOURCES = (("itemknn", 40), ("rp3beta", 40), ("copurchase", 30), ("popular", 20))


# --------------------------------------------------------------------------------------
# candidate rules
# --------------------------------------------------------------------------------------


def test_row_wise_top_n_matches_the_single_row_rule():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(7, 50)).astype(np.float32)
    scores[:, ::7] = scores[:, 1:2]  # ties, broken on the lower index
    scores[2, 5:] = -np.inf  # a row with fewer finite scores than n
    ids, vals = C.top_n_rows(scores, 12)
    for row in range(len(scores)):
        want = C.top_n(scores[row], 12)
        keep = np.isfinite(vals[row])
        assert ids[row][keep].tolist() == want.tolist()
    assert np.isfinite(vals[2]).sum() == 5


def test_a_tie_through_the_cut_goes_to_the_lower_index_however_numpy_partitions(monkeypatch):
    rng = np.random.default_rng(2)
    scores = rng.integers(0, 3, (30, 400)).astype(np.float32)  # about 130 items share the best score
    scores[4, 6:] = -np.inf  # fewer finite scores than n
    index = np.arange(400)
    expected = np.stack([np.lexsort((index, -row))[:25] for row in scores])

    def check():
        ids, vals = C.top_n_rows(scores, 25)
        for row in range(len(scores)):
            finite = min(25, int(np.isfinite(scores[row]).sum()))  # the padding after it is not read
            assert ids[row][:finite].tolist() == expected[row][:finite].tolist()
            assert vals[row][:finite].tolist() == scores[row, expected[row][:finite]].tolist()
            assert np.isneginf(vals[row][finite:]).all()
            assert C.top_n(scores[row], 25).tolist() == expected[row][:finite].tolist()

    check()
    real = np.argpartition

    def other_machine(a, kth, axis=-1):  # a different, equally valid set of tied items
        if a.ndim == 1:
            return len(a) - 1 - real(a[::-1], kth)
        return a.shape[1] - 1 - real(a[:, ::-1], kth, axis=axis)

    monkeypatch.setattr(np, "argpartition", other_machine)
    check()


def test_no_evidence_rule_and_reciprocal_rank_fusion_by_hand():
    assert np.isneginf(C.clean(np.array([0.5, 0.0, -1.0]), "item-item")[1:]).all()
    assert np.isfinite(C.clean(np.array([0.5, 0.0, -1.0]), "latent")).all()
    ids, sc = C.rrf_merge([(1.0, np.array([7, 3])), (0.5, np.array([3, 9]))])
    assert ids.tolist() == [3, 7, 9]
    assert sc.tolist() == pytest.approx([1 / 62 + 0.5 / 61, 1 / 61, 0.5 / 62])


# --------------------------------------------------------------------------------------
# features
# --------------------------------------------------------------------------------------


def _table(n=6):
    return F.ItemTable(
        log_pop=np.arange(n, dtype=np.float32),
        log_recent=np.zeros(n, dtype=np.float32),
        mean_rating=np.full(n, np.nan, dtype=np.float32),
        price_log=np.log1p(np.array([10, 10, 20, 40, np.nan, 10], dtype=np.float32)),
        age_days=np.ones(n, dtype=np.float32),
        dept=np.array([0, 0, 1, 1, 0, 1], dtype=np.int16),
        cat=np.array([0, 1, 2, 3, 0, 2], dtype=np.int32),
        cat_l1=np.array([0, 0, 1, 1, 0, 1], dtype=np.int32),
        brand=np.array([1, 0, 2, 2, 1, 0], dtype=np.int32),
        cut_ms=0,
    )


def test_feature_rows_by_hand():
    table = _table()
    names = F.feature_names(["a", "b"])
    col = {n: j for j, n in enumerate(names)}
    lists = {"a": (np.array([3, 2, 5]), np.array([9.0, 6.0, 3.0])), "b": (np.array([2]), np.array([0.4]))}
    vectors = np.eye(6, dtype=np.float32)
    X = F.build(table, ["a", "b"], np.array([0, 2]), np.array([5, 2, 3]), lists, vectors)
    assert X.shape == (3, len(names))
    # item 5: third in a, absent from b
    assert X[0, col["rank_in_a"]] == 2 and X[0, col["score_in_a"]] == 0.0
    assert np.isnan(X[0, col["rank_in_b"]]) and np.isnan(X[0, col["score_in_b"]])
    assert X[0, col["n_lists"]] == 1 and X[0, col["rrf"]] == pytest.approx(1 / 63)
    # item 2: second in a (rescaled score one half), first and only in b (a one-item list scores 1)
    assert X[1, col["rank_in_a"]] == 1 and X[1, col["score_in_a"]] == pytest.approx(0.5)
    assert X[1, col["rank_in_b"]] == 0 and X[1, col["score_in_b"]] == 1.0
    assert X[1, col["n_lists"]] == 2 and X[1, col["rrf"]] == pytest.approx(1 / 62 + 1 / 61)
    # history [0, 2]: item 3 shares the level-1 category and the brand of item 2, not of item 0
    assert X[2, col["share_l1"]] == 0.5 and X[2, col["share_brand"]] == 0.5 and X[2, col["share_leaf"]] == 0.0
    assert X[2, col["last_same_l1"]] == 1.0 and X[2, col["hist_len"]] == 2
    # an unknown brand (code 0) never counts as "the same brand"
    assert X[0, col["share_brand"]] == 0.0
    # price against the median of the history's log prices
    median = np.median(np.log1p([10.0, 20.0]))
    assert X[2, col["price_vs_hist"]] == pytest.approx(np.log1p(40.0) - median, rel=1e-5)
    # one-hot text vectors: similarity to the last item is 1 only for that item (which is a candidate here)
    assert X[1, col["text_cos_last"]] == 1.0 and X[2, col["text_cos_last"]] == 0.0
    assert X[:, col["log_pop"]].tolist() == [5.0, 2.0, 3.0]

    empty = F.build(table, ["a", "b"], np.array([], dtype=np.int64), np.array([1]), {}, None)
    assert empty[0, col["hist_len"]] == 0 and np.isnan(empty[0, col["share_l1"]])
    assert empty[0, col["n_lists"]] == 0 and np.isnan(empty[0, col["text_cos_mean"]])
    assert {F.label(n) for n in names} >= {"Rank in a", "Score in b", "Popularity"}


def test_item_table_never_reads_past_its_cut(tiny_ds):
    table = F.ItemTable.build(tiny_ds, TRAIN, brands=None)
    assert np.allclose(table.log_pop, np.log1p(tiny_ds.item_counts(TRAIN)))
    never = tiny_ds.item_counts(TRAIN) == 0
    assert np.isnan(table.age_days[never]).all() and np.isfinite(table.age_days[~never]).all()
    assert (table.age_days[~never] >= 0).all() and table.cut_ms == tiny_ds.t_val

    # rewrite everything after the cut: the training-period table must not move
    later = tiny_ds.split > TRAIN
    rng = np.random.default_rng(3)
    changed = dataclasses.replace(
        tiny_ds,
        item=np.where(later, rng.integers(0, tiny_ds.n_items, len(later)), tiny_ds.item).astype(np.int32),
        rating=np.where(later, 1.0, tiny_ds.rating).astype(np.float32),
    )
    again = F.ItemTable.build(changed, TRAIN, brands=None)
    for name in ("log_pop", "log_recent", "mean_rating", "age_days"):
        assert np.array_equal(getattr(table, name), getattr(again, name), equal_nan=True)
    moved = F.ItemTable.build(changed, VAL, brands=None)
    assert not np.array_equal(moved.log_pop, F.ItemTable.build(tiny_ds, VAL, brands=None).log_pop)

    brands = ["Acme", "acme ", "", None, "Dune"] + [""] * (tiny_ds.n_items - 5)
    coded = F.ItemTable.build(tiny_ds, TRAIN, brands=brands).brand
    assert coded[0] == coded[1] != 0 and coded[2] == coded[3] == 0 and coded[4] not in (0, coded[0])


# --------------------------------------------------------------------------------------
# the ranker, end to end on the synthetic dataset
# --------------------------------------------------------------------------------------


def _fitted(ds, upto):
    from reco.eval.zoo import ZOO

    out = {}
    for name, _ in SOURCES:
        entry = ZOO[name]
        model = entry.cls(**entry.defaults)
        model.name = name
        out[name] = model.fit(ds, upto=upto)
    return out


@pytest.fixture(scope="module")
def trained(tiny_ds):
    early, late = _fitted(tiny_ds, TRAIN), _fitted(tiny_ds, VAL)
    ranker = LTRRanker(sources=[{"model": n, "n": k} for n, k in SOURCES]).bind(early)
    report = fit_ranker(ranker, tiny_ds, VAL, max_users=None, trials=2, rounds=60, threads=2)
    return ranker, report, early, late


def test_training_rows_are_labelled_from_the_label_period_only(tiny_ds, trained):
    ranker, report, _, _ = trained
    fit_set = report["fit_set"]
    assert fit_set.X.shape == (int(fit_set.group.sum()), len(ranker.feature_names))
    assert len(fit_set.y) == fit_set.X.shape[0] and len(fit_set.users) == len(fit_set.group)
    hist = tiny_ds.histories(TRAIN)
    val, test = tiny_ds.targets(VAL), tiny_ds.targets(TEST)
    rows = np.cumsum(np.concatenate(([0], fit_set.group)))
    assert set(report["fit_users"]).isdisjoint(report["held_users"])
    assert set(fit_set.users) <= set(report["fit_users"])
    # rebuild one group and check every label against the validation period
    again = collect(ranker, tiny_ds, VAL, fit_set.users[:1], max_neg=10_000)
    u = int(fit_set.users[0])
    batch = HistoryBatch.from_histories(hist, np.array([u]), max_len=200)
    cands, _ = ranker.candidates(batch)[0]
    assert len(again.y) == len(cands) and not np.isin(cands, hist.of(u)).any()
    assert again.y.tolist() == [int(val[u, c] > 0) for c in cands]
    # every group has a positive and a negative, and positives are validation-period items
    for g in range(len(fit_set.group)):
        y = fit_set.y[rows[g] : rows[g + 1]]
        assert 0 < y.sum() < len(y)
    assert fit_set.n_targets_retrieved <= fit_set.n_targets == int(val[report["fit_users"]].sum())
    assert 0 < report["candidates"]["target_recall"] <= 1
    assert test.nnz > 0  # the test period exists and was never asked for above
    assert len(label_users(tiny_ds, VAL, 50, seed=1)) == 50


def test_score_is_the_serving_path_and_survives_a_save(tiny_ds, trained, tmp_path):
    ranker, report, _, _ = trained
    hist = tiny_ds.histories(TRAIN)
    users = report["held_users"][:16]
    batch = HistoryBatch.from_histories(hist, users, max_len=200)
    scores = ranker.score(batch)
    assert scores.shape == (len(users), tiny_ds.n_items) and scores.dtype == np.float32
    for row, (cands, lists) in enumerate(ranker.candidates(batch)):
        direct = ranker.rank(batch.items[row], cands, lists)
        np.testing.assert_allclose(scores[row, cands], direct, rtol=1e-5, atol=1e-6)
        outside = np.setdiff1d(np.arange(tiny_ds.n_items), cands)
        assert scores[row, outside].max() < scores[row, cands].min()  # candidates always come first
        assert not np.isin(cands, batch.items[row]).any()

    ranker.meta["note"] = "roundtrip"
    ranker.save(tmp_path / "ltr")
    loaded = load_model(tmp_path / "ltr")
    assert isinstance(loaded, LTRRanker) and loaded.source_names == ranker.source_names
    loaded.bind(ranker._lookup)
    np.testing.assert_allclose(loaded.score(batch), scores, rtol=1e-5, atol=1e-5)

    explained = ranker.explain(batch.items[0], *ranker.candidates(batch)[0])
    cands, lists = ranker.candidates(batch)[0]
    X = ranker.features(batch.items[0], cands, lists)
    full = np.asarray(ranker.booster.predict(X, pred_contrib=True))
    np.testing.assert_allclose(
        full.sum(axis=1), ranker.rank(batch.items[0], cands, lists), rtol=1e-6, atol=1e-6
    )
    assert len(explained) == len(cands) and all(len(e) <= 6 for e in explained)
    assert all({"feature", "value", "contribution"} == set(c) for e in explained for c in e)


def test_ranker_is_evaluated_like_any_model_and_beats_popularity(tiny_ds, trained):
    ranker, report, early, late = trained
    val = evaluate(ranker, tiny_ds, EvalConfig(split=VAL, users=report["held_users"], n_boot=0, ks=(10,)))
    assert val.n_users <= len(report["held_users"]) and val.family == "ranker"

    refit_all(ranker, report, threads=2)
    ranker.table = F.ItemTable.build(tiny_ds, VAL)
    ranker.bind(late)
    test = evaluate(ranker, tiny_ds, EvalConfig(split=TEST, n_boot=0, ks=(10,)))
    popular = evaluate(late["popular"], tiny_ds, EvalConfig(split=TEST, n_boot=0, ks=(10,)))
    knn = evaluate(late["itemknn"], tiny_ds, EvalConfig(split=TEST, n_boot=0, ks=(10,)))
    assert test.metrics["ndcg@10"]["value"] > popular.metrics["ndcg@10"]["value"]
    assert test.metrics["ndcg@10"]["value"] > 0.7 * knn.metrics["ndcg@10"]["value"]
    ranker.bind(early)  # leave the module fixture as the other tests expect it
    ranker.table = F.ItemTable.build(tiny_ds, TRAIN)


def test_unbound_or_partly_bound_ranker_degrades_instead_of_failing(tiny_ds, trained):
    ranker, report, early, _ = trained
    hist = tiny_ds.histories(TRAIN)
    batch = HistoryBatch.from_histories(hist, report["held_users"][:4], max_len=200)
    partial = LTRRanker(sources=ranker.params["sources"]).bind({"popular": early["popular"]})
    partial.booster, partial.table, partial.n_items = ranker.booster, ranker.table, ranker.n_items
    scores = partial.score(batch)
    assert np.isfinite(scores).all()
    cands, lists = partial.candidates(batch)[0]
    assert set(lists) == {"popular"} and len(cands) == 20
    empty = LTRRanker(sources=ranker.params["sources"])
    empty.booster, empty.table, empty.n_items = ranker.booster, ranker.table, ranker.n_items
    assert np.isfinite(empty.score(batch)).all()  # no retrievers at all: popularity order


# --------------------------------------------------------------------------------------
# in the engine
# --------------------------------------------------------------------------------------


def test_engine_applies_the_ranker_and_reports_feature_contributions(tiny_ds, tiny_catalog, trained):
    from reco.serving.engine import Engine, ModelStore, RecContext
    from reco.serving.policy import PolicySpec, RetrieverSpec, load_policies

    ranker, _, early, _ = trained
    store = ModelStore(root=Path("does-not-exist"))
    for name, model in early.items():
        store.put(name, model)
    assert ranker.params["text_model"] is None  # fitted without text vectors, and the params say so
    served = LTRRanker(sources=ranker.params["sources"], text_model=ranker.params["text_model"])
    served.booster, served.table, served.n_items = ranker.booster, ranker.table, ranker.n_items
    store.put("ltr", served)
    book = load_policies()
    retrievers = tuple(RetrieverSpec(model=n, weight=1.0, n=k) for n, k in SOURCES)
    book.policies["t_ltr"] = PolicySpec(
        id="t_ltr", name="ranked", family="ranker", description="", retrievers=retrievers, ranker="ltr",
        fallback="popular",
    )  # fmt: skip
    book.policies["t_rrf"] = dataclasses.replace(book.policies["t_ltr"], id="t_rrf", ranker=None)
    engine = Engine(tiny_catalog, book, store)

    hist = tiny_ds.histories(TRAIN)
    user = int(np.flatnonzero(hist.lengths() >= 6)[0])
    history = hist.of(user).tolist()
    ctx = RecContext(surface="home_for_you", policy_id="t_ltr", history=history, seed=3, trace=True)
    slate = engine.recommend(ctx)
    assert slate.policy.id == "t_ltr" and len(slate.items) == 12
    assert (np.diff(slate.pool_scores) <= 1e-9).all()

    # the pool is the ranker's own order: the same numbers score() gives the offline evaluator
    offline = ranker.score(HistoryBatch(items=[np.asarray(history, dtype=np.int32)]))[0]
    np.testing.assert_allclose(slate.pool_scores, offline[slate.pool_ids], rtol=1e-5, atol=1e-5)
    best = np.argsort(-offline, kind="stable")[: len(slate.pool_ids)]
    assert set(slate.pool_ids) == set(best.tolist())

    plain = engine.recommend(dataclasses.replace(ctx, policy_id="t_rrf"))
    assert plain.pool_ids != slate.pool_ids  # the ranker changed the order
    assert all(t["contributions"] == [] for t in plain.traces)

    for trace in slate.traces:
        names = [(s["stage"], s["name"]) for s in trace["stages"]]
        assert ("ranking", "weighted RRF") in names and ("ranking", "ltr (learned ranker)") in names
        assert trace["contributions"] and all(c["contribution"] != 0 for c in trace["contributions"])
    assert sum(slate.propensities) > 0 and all(0 < p <= 1 for p in slate.propensities)

    # no history: only the popularity retriever speaks, and the ranker still orders its list
    cold = engine.recommend(RecContext(surface="home_for_you", policy_id="t_ltr", seed=3))
    assert len(cold.items) == 12

    # the ranker's artifact missing: the policy still serves, and says what it runs without
    bare = ModelStore(root=Path("does-not-exist"))
    for name, model in early.items():
        bare.put(name, model)
    degraded = Engine(tiny_catalog, book, bare).recommend(dataclasses.replace(ctx, trace=False))
    assert len(degraded.items) == 12 and any("ltr" in note for note in degraded.notes)

    # the ranker is there but one of its retrievers is not: it would see inputs it was never trained
    # on, so the engine serves the merged order (the same pool as the policy without a ranker)
    gap = ModelStore(root=Path("does-not-exist"))
    dropped = SOURCES[0][0]
    for name, model in early.items():
        if name != dropped:
            gap.put(name, model)
    gap.put("ltr", served)
    partial = Engine(tiny_catalog, book, gap)
    unranked = partial.recommend(dataclasses.replace(ctx, trace=False))
    reference = partial.recommend(dataclasses.replace(ctx, policy_id="t_rrf", trace=False))
    assert unranked.policy.id == "t_ltr" and unranked.pool_ids == reference.pool_ids
    assert any("not used" in note for note in unranked.notes)
    assert any(dropped in note for note in unranked.notes)
