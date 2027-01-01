"""The export for the metric cross-check holds exactly what the evaluator scored."""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from reco.data.store import TEST
from reco.eval import crosscheck
from reco.eval import metrics as M
from reco.eval.evaluator import EvalConfig, evaluate


def test_the_export_holds_what_the_evaluator_scored(tiny_ds, tiny_models, tmp_path):
    model = tiny_models.get("itemknn")
    cfg = EvalConfig(split=TEST, ks=(5, 10), max_users=40, seed=3, n_boot=0)
    summary = crosscheck.export(model, tiny_ds, cfg, out_dir=tmp_path)

    reco = pl.read_parquet(tmp_path / "reco.parquet")
    interactions = pl.read_parquet(tmp_path / "interactions.parquet")
    saved = json.loads((tmp_path / "ours.json").read_text(encoding="utf-8"))
    assert saved == summary
    result = evaluate(model, tiny_ds, cfg)
    assert summary["n_users"] == result.n_users == reco["user_id"].n_unique() <= 40
    assert summary["ours"] == {
        f"{name}@{k}": result.metrics[f"{name}@{k}"]["value"] for name in crosscheck.COMPARED for k in cfg.ks
    }

    # every user has one list of 10, ranked from 1, without repeats and without anything already bought
    assert reco.height == summary["n_users"] * 10
    assert (
        reco.group_by("user_id").agg(pl.col("rank").sort()).get_column("rank").to_list()
        == [list(range(1, 11))] * summary["n_users"]
    )
    assert reco.select(pl.struct("user_id", "item_id").n_unique()).item() == reco.height
    hist = tiny_ds.histories(TEST - 1)
    for user, items in reco.group_by("user_id").agg("item_id").iter_rows():
        assert not set(items) & set(hist.of(user).tolist())

    # the relevant items are the test-period items of exactly these users, one row per pair
    assert interactions.select(pl.struct("user_id", "item_id").n_unique()).item() == interactions.height
    assert set(interactions["user_id"].to_list()) == set(reco["user_id"].to_list())
    targets = tiny_ds.targets(TEST)
    assert interactions.height == int(targets[np.array(sorted(set(reco["user_id"].to_list())))].sum())


def test_the_files_alone_give_the_same_numbers(tiny_ds, tiny_models, tmp_path):
    """What a second implementation does with the files, done here by hand for recall and NDCG."""
    cfg = EvalConfig(split=TEST, ks=(5, 10), max_users=40, seed=3, n_boot=0)
    summary = crosscheck.export(tiny_models.get("itemknn"), tiny_ds, cfg, out_dir=tmp_path)
    reco = pl.read_parquet(tmp_path / "reco.parquet").sort("user_id", "rank")
    relevant: dict[int, set[int]] = {}
    for user, item in pl.read_parquet(tmp_path / "interactions.parquet").iter_rows():
        relevant.setdefault(user, set()).add(item)
    users = sorted(relevant)
    lists = {
        user: items
        for user, items in reco.group_by("user_id", maintain_order=True).agg("item_id").iter_rows()
    }
    hits = np.array([[item in relevant[user] for item in lists[user]] for user in users])
    n_relevant = np.array([len(relevant[user]) for user in users])
    for k in cfg.ks:
        assert np.isclose(
            M.recall_at_k(hits, n_relevant, k).mean(), summary["ours"][f"recall@{k}"], atol=1e-12
        )
        assert np.isclose(M.ndcg_at_k(hits, n_relevant, k).mean(), summary["ours"][f"ndcg@{k}"], atol=1e-12)
