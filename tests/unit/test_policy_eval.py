"""Whole policies are scored through the serving engine, by the evaluator that scores models."""

from __future__ import annotations

import json

import numpy as np
import pytest

from reco.data.store import TEST, VAL
from reco.eval import policy_eval, runner
from reco.eval.evaluator import EvalConfig, evaluate
from reco.models.base import HistoryBatch


def test_greedy_reading_is_the_engines_pool_and_sampled_is_the_slate(tiny_engine, tiny_ds):
    from reco.serving.engine import RecContext

    hist = tiny_ds.histories(VAL)
    user = int(np.flatnonzero(hist.lengths() >= 8)[0])
    history = hist.of(user)
    greedy = policy_eval.ServedPolicy(tiny_engine, "for_you")
    sampled = policy_eval.ServedPolicy(tiny_engine, "for_you", sampled=True)
    batch = HistoryBatch(items=[history])
    g, s = greedy.score(batch)[0], sampled.score(batch)[0]
    request = int(history.astype(np.int64).sum() % 2_000_000_011) + len(history)
    slate = tiny_engine.recommend(
        RecContext(surface="home_for_you", policy_id="for_you", history=history.tolist(), seed=request)
    )
    assert np.argsort(-g, kind="stable")[: len(slate.pool_ids)].tolist() == slate.pool_ids
    assert np.argsort(-s, kind="stable")[: len(slate.items)].tolist() == slate.items
    assert set(np.flatnonzero(s > -1e5).tolist()) == set(slate.pool_ids)  # the same pool, reordered
    assert not np.isin(history, np.flatnonzero(g > -1e5)).any()  # the surface excludes what is owned
    assert greedy.family == tiny_engine.book.get("for_you").family
    np.testing.assert_array_equal(sampled.score(batch)[0], s)  # the same user draws the same slate again


def test_single_retriever_policy_scores_like_its_model(tiny_engine, tiny_ds):
    cfg = EvalConfig(split=TEST, ks=(10,), n_boot=0)
    as_policy = evaluate(policy_eval.ServedPolicy(tiny_engine, "itemknn"), tiny_ds, cfg)
    as_model = evaluate(tiny_engine.model("itemknn"), tiny_ds, cfg)
    assert as_policy.n_users == as_model.n_users
    assert as_policy.metrics["ndcg@10"]["value"] == pytest.approx(
        as_model.metrics["ndcg@10"]["value"], rel=0.05
    )


def test_exploration_costs_accuracy_and_buys_coverage(tiny_engine, tiny_ds):
    greedy = policy_eval.evaluate_policy(tiny_engine, tiny_ds, "for_you", max_users=None, n_boot=0)
    shown = policy_eval.evaluate_policy(
        tiny_engine, tiny_ds, "for_you", sampled=True, max_users=None, n_boot=0
    )
    assert shown.metrics["ndcg@10"]["value"] < greedy.metrics["ndcg@10"]["value"]
    assert shown.metrics["coverage@10"]["value"] >= greedy.metrics["coverage@10"]["value"]
    assert shown.metrics["ndcg@10"]["value"] > 0.5 * greedy.metrics["ndcg@10"]["value"]  # it explores, gently


def test_a_policy_that_cannot_serve_is_an_error_not_a_silent_substitute(tiny_engine, tiny_ds):
    with pytest.raises(KeyError):
        policy_eval.ServedPolicy(tiny_engine, "no_such_policy")
    hist = tiny_ds.histories(VAL)
    batch = HistoryBatch(items=[hist.of(int(np.flatnonzero(hist.lengths() >= 8)[0]))])
    with pytest.raises(RuntimeError, match="not available"):
        policy_eval.ServedPolicy(tiny_engine, "als").score(batch)  # its artifact is not in the test store


def test_ablation_measures_what_is_loaded_and_names_what_is_not(tiny_engine, tiny_ds, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "EVAL_DIR", tmp_path / "eval")
    monkeypatch.setattr(runner, "LAB_DIR", tmp_path / "lab")
    result = policy_eval.run_ablation(tiny_ds, engine=tiny_engine, max_users=150)
    measured = {(r["policy"], r["sampled"]) for r in result["rows"]}
    assert ("rp3beta", False) in measured and "twotower" in result["skipped"]
    assert all(r["n_users"] == result["n_users"] for r in result["rows"])  # every row on the same users
    assert (tmp_path / "eval" / "ablation.json").is_file()
    doc = policy_eval.lab_doc(result)
    assert doc["kind"] == "ablation"
    table, bar, scatter, note = doc["data"]["sections"][0]["blocks"]
    assert len(table["rows"]) == len(result["rows"]) and {"ndcg@10", "coverage@10"} <= set(table["rows"][0])
    assert len(bar["categories"]) == len(bar["series"][0]["values"]) == len(bar["series"][0]["errors"])
    assert all(
        lo <= v <= hi
        for v, (lo, hi) in zip(bar["series"][0]["values"], bar["series"][0]["errors"], strict=True)
    )
    assert len(scatter["points"]) == len(result["rows"]) and "twotower" in note["text"]
    assert policy_eval.write(result).is_file()


def _val_row(root, name: str, score: float) -> None:
    path = root / "val" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"metrics": {"ndcg@10": {"value": score}}}))


def test_the_single_retriever_rows_are_the_best_on_validation_that_the_engine_can_serve(
    tiny_engine, tmp_path, monkeypatch
):
    monkeypatch.setattr(runner, "EVAL_DIR", tmp_path / "eval")
    assert policy_eval.best_on_validation(("rp3beta", "itemknn"), "rp3beta") == "rp3beta"  # no rows saved
    plan = dict((label, policy) for label, policy, _, _ in policy_eval.ablation_plan(tiny_engine))
    assert plan["Best classical retriever"] == "rp3beta" and plan["Best neural retriever"] == "twotower"

    _val_row(tmp_path / "eval", "rp3beta", 0.01)
    _val_row(tmp_path / "eval", "itemknn", 0.02)
    _val_row(tmp_path / "eval", "als", 0.09)  # the best row, but its model is not in the test store
    _val_row(tmp_path / "eval", "sasrec", 0.5)
    assert policy_eval.best_on_validation(("rp3beta", "itemknn", "als"), "rp3beta") == "als"
    plan = dict((label, policy) for label, policy, _, _ in policy_eval.ablation_plan(tiny_engine))
    assert plan["Best classical retriever"] == "itemknn"
    assert (
        plan["Best neural retriever"] == "twotower"
    )  # no neural model is loaded: the fallback, then skipped
    assert [label for label, *_ in policy_eval.ablation_plan(tiny_engine)][2] == "Merged retrievers"


def test_named_rows_are_measured_again_and_the_others_are_kept(tiny_engine, tiny_ds, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "EVAL_DIR", tmp_path / "eval")
    monkeypatch.setattr(runner, "LAB_DIR", tmp_path / "lab")
    first = policy_eval.run_ablation(tiny_ds, engine=tiny_engine, max_users=150)
    path = tmp_path / "eval" / "ablation.json"
    saved = json.loads(path.read_text())
    assert saved["seed"] == 0 and saved["max_users"] == 150
    for row in saved["rows"]:
        row["seconds"] = -1.0  # a mark on every stored row
    path.write_text(json.dumps(saved))

    _val_row(tmp_path / "eval", "itemknn", 0.9)  # the choice of the classical row changes
    again = policy_eval.run_ablation(
        tiny_ds, engine=tiny_engine, max_users=150, only=["Best classical retriever"]
    )
    assert [r["label"] for r in again["rows"]] == [r["label"] for r in first["rows"]]
    fresh = [r for r in again["rows"] if r["seconds"] >= 0]
    assert [(r["label"], r["policy"]) for r in fresh] == [("Best classical retriever", "itemknn")]
    assert again["skipped"] == first["skipped"]

    with pytest.raises(ValueError, match="another dataset, user sample or seed"):
        policy_eval.run_ablation(
            tiny_ds, engine=tiny_engine, max_users=150, seed=1, only=["Merged retrievers"]
        )
    with pytest.raises(ValueError, match="no such row"):
        policy_eval.run_ablation(tiny_ds, engine=tiny_engine, max_users=150, only=["No such stage"])
