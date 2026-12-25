"""Tune -> final fit -> leaderboard, end to end on the synthetic dataset."""

from __future__ import annotations

import json

import pytest
import yaml

from reco.eval import runner, zoo
from reco.models import load_model


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "EVAL_DIR", tmp_path / "eval")
    monkeypatch.setattr(runner, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(runner, "MODEL_TRAIN_DIR", tmp_path / "models_train")
    monkeypatch.setattr(runner, "LAB_DIR", tmp_path / "lab")
    monkeypatch.setattr(runner.config, "CONFIGS", tmp_path / "configs")
    monkeypatch.setattr(zoo.config, "CONFIGS", tmp_path / "configs")
    return tmp_path


def test_every_zoo_entry_builds_and_its_search_space_only_names_real_parameters():
    import inspect

    import numpy as np

    rng = np.random.default_rng(0)
    for name, entry in zoo.ZOO.items():
        model = entry.build()
        assert model.name == name
        for _ in range(5):
            sample = {k: s(rng) for k, s in entry.space.items()}
            entry.cls(**{**entry.defaults, **sample})  # must construct
        accepted = set()
        for klass in entry.cls.__mro__:
            if "__init__" in vars(klass):
                accepted |= set(inspect.signature(klass.__init__).parameters)
        unknown = (set(entry.space) | set(entry.defaults)) - accepted
        assert not unknown, f"{name}: parameters not accepted by any constructor: {unknown}"


def test_tune_writes_config_and_trial_zero_is_the_defaults(tiny_ds, sandbox):
    out = runner.tune("itemknn", tiny_ds, n_trials=3, max_users=200, seed=1)
    assert out["trials"][0]["params"] == zoo.ZOO["itemknn"].defaults
    assert out["best"]["ndcg@10"] == max(t["ndcg@10"] for t in out["trials"])
    doc = yaml.safe_load((sandbox / "configs" / "models" / "itemknn.yaml").read_text())
    assert doc["params"] == out["best"]["params"]
    assert zoo.tuned_params("itemknn") == doc["params"]
    # the next build picks the tuned values up
    assert zoo.ZOO["itemknn"].build().params["shrink"] == doc["params"]["shrink"]


def test_models_without_a_search_space_run_one_trial(tiny_ds, sandbox):
    out = runner.tune("popular", tiny_ds, n_trials=5, max_users=100)
    assert out["n_trials"] == 1


def test_final_run_saves_the_evaluated_model_and_the_leaderboard(tiny_ds, sandbox):
    import numpy as np

    from reco.data.store import VAL
    from reco.models.base import HistoryBatch

    res = {name: runner.run_final(name, tiny_ds) for name in ("popular", "itemknn")}
    assert set(res["itemknn"]) == {"val", "test"}

    loaded = load_model(sandbox / "models" / "itemknn")
    assert loaded.meta["trained_upto"] == "val"
    assert loaded.meta["dataset_version"] == tiny_ds.version
    # the saved artifact reproduces the reported test number exactly
    assert loaded.meta["test_ndcg10"] == res["itemknn"]["test"].metrics["ndcg@10"]["value"]
    hist = tiny_ds.histories(VAL)
    batch = HistoryBatch.from_histories(hist, np.arange(8))
    fresh = zoo.ZOO["itemknn"].build().fit(tiny_ds, upto=VAL)
    np.testing.assert_allclose(loaded.score(batch), fresh.score(batch), rtol=1e-5, atol=1e-6)

    # the training-period copy (for the ranker's features) is a different fit, saved separately
    from reco.data.store import TRAIN

    early = load_model(sandbox / "models_train" / "itemknn")
    assert early.meta["trained_upto"] == "train"
    train_fit = zoo.ZOO["itemknn"].build().fit(tiny_ds, upto=TRAIN)
    np.testing.assert_allclose(early.score(batch), train_fit.score(batch), rtol=1e-5, atol=1e-6)

    paths = runner.build_leaderboard(tiny_ds.version, "note")
    board = json.loads(paths["test"].read_text())
    assert board["rows"][0]["model"] == "itemknn"  # sorted by ndcg@10, personalised first
    assert {r["model"] for r in board["rows"]} == {"popular", "itemknn"}
    row = board["rows"][0]
    assert row["split"] == "test" and row["trained_on"] == "amazon_reviews"
    assert {"value", "ci_low", "ci_high"} <= set(row["metrics"]["ndcg@10"])


def test_leaderboard_rows_match_the_api_schema(tiny_ds, sandbox):
    from recoapi.schemas import Leaderboard

    runner.run_final("popular", tiny_ds, save_model=False)
    paths = runner.build_leaderboard(tiny_ds.version, "note")
    for path in paths.values():
        Leaderboard.model_validate_json(path.read_text())
