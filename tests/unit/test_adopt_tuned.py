"""`scripts/adopt_tuned.py`: tuned models from another machine come in complete, checked, or not at all."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
VERSION = "abc123"


@pytest.fixture(scope="module")
def adopt():
    spec = importlib.util.spec_from_file_location("adopt_tuned", ROOT / "scripts" / "adopt_tuned.py")
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["adopt_tuned"] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _run(
    source: Path, model: str, *, lr=0.01, trials=10, tuned_at="2027-01-02T01:00:00+00:00", test=0.02
) -> dict:
    """The five pieces a tuning run leaves, consistent with each other."""
    chosen = {"d": 8, "lr": lr, "epochs": 3}
    (source / "configs" / "models").mkdir(parents=True, exist_ok=True)
    (source / "configs" / "models" / f"{model}.yaml").write_text(
        yaml.safe_dump(
            {
                "model": model,
                "params": chosen,
                "validation_score": 0.03,
                "trials": trials,
                "dataset_version": VERSION,
            }
        )
    )
    tried = [{"trial": t, "ndcg@10": 0.03 if t == 0 else 0.01} for t in range(trials)]
    _write(
        source / "artifacts/eval/tuning" / f"{model}.json",
        {"n_trials": trials, "budget": trials, "trials": tried, "tuned_at": tuned_at},
    )
    _write(source / "artifacts/eval/training" / f"{model}.json", {"model": model, "params": chosen})
    _write(
        source / "artifacts/eval/test" / f"{model}.json",
        {"split": "test", "params": {**chosen, "label": model}, "metrics": {"ndcg@10": {"value": test}}},
    )
    _write(
        source / "artifacts/models" / model / "model.json",
        {
            "params": {**chosen, "label": model},
            "meta": {"trained_upto": "val", "dataset_version": VERSION, "test_ndcg10": test},
        },
    )
    (source / "artifacts/models" / model / "weights.bin").write_bytes(b"served " + source.name.encode())
    return chosen


def _train(
    source: Path,
    model: str,
    chosen: dict,
    *,
    at="2027-01-02T01:05:00+00:00",
    refit=False,
    best_epoch=None,
    best_metric=0.03,
) -> None:
    """The two training-period pieces: as the tuning run leaves them (its best trial, stopped early
    under the search's limit of 30 epochs), or with `refit` as `reco train refit-train` does."""
    if refit:
        params = {**chosen, "label": model}
        training = {"epochs_run": chosen["epochs"], "best_epoch": chosen["epochs"], "best_metric": None}
    else:
        best = chosen["epochs"] if best_epoch is None else best_epoch
        params = {**chosen, "epochs": 30, "label": model}
        training = {"epochs_run": best + 3, "best_epoch": best, "best_metric": best_metric}
    _write(
        source / "artifacts/eval/val" / f"{model}.json",
        {"split": "val", "params": params, "evaluated_at": at},
    )
    _write(
        source / "artifacts/models_train" / model / "model.json",
        {
            "params": params,
            "meta": {"trained_upto": "train", "dataset_version": VERSION, "training": training},
        },
    )
    (source / "artifacts/models_train" / model / "weights.bin").write_bytes(b"train " + source.name.encode())


@pytest.fixture
def dest(tmp_path) -> Path:
    """A checkout with a one-trial model of each name in place."""
    d = tmp_path / "checkout"
    _write(d / "data/processed/manifest.json", {"dataset_version": VERSION})
    for model in ("a", "b"):
        chosen = _run(d, model, trials=1, tuned_at="2026-12-25T00:00:00+00:00", test=0.01)
        _train(d, model, chosen, at="2026-12-25T00:00:00+00:00")
    return d


def _served(dest: Path, model: str) -> bytes:
    return (dest / "artifacts/models" / model / "weights.bin").read_bytes()


def test_a_complete_source_is_copied_in_and_the_old_files_are_kept(adopt, dest, tmp_path, capsys):
    vm = tmp_path / "vm1"
    _train(vm, "a", _run(vm, "a"))
    assert adopt.main(["--models", "a", "--dest", str(dest), str(vm)]) == 0  # the plan alone
    assert _served(dest, "a") == b"served checkout" and not (dest / "artifacts/backup").exists()

    assert adopt.main(["--models", "a", "--dest", str(dest), "--apply", str(vm)]) == 0
    assert "copied 7 pieces for 1 models" in capsys.readouterr().out
    assert _served(dest, "a") == b"served vm1"
    assert (dest / "artifacts/models_train/a/weights.bin").read_bytes() == b"train vm1"
    assert yaml.safe_load((dest / "configs/models/a.yaml").read_text())["trials"] == 10
    assert (
        json.loads((dest / "artifacts/eval/test/a.json").read_text())["metrics"]["ndcg@10"]["value"] == 0.02
    )
    backup = dest / "artifacts/backup/before-tuning"
    assert (backup / "artifacts/models/a/weights.bin").read_bytes() == b"served checkout"
    assert yaml.safe_load((backup / "configs/models/a.yaml").read_text())["trials"] == 1
    assert _served(dest, "b") == b"served checkout"  # a model that was not named is not touched

    with pytest.raises(FileExistsError):  # a second run would overwrite the only copy of the old files
        adopt.main(["--models", "a", "--dest", str(dest), "--apply", str(vm)])


def test_the_training_period_model_may_come_from_another_source_if_its_settings_match(adopt, dest, tmp_path):
    vm1, vm2, stale = tmp_path / "vm1", tmp_path / "vm2", tmp_path / "stale"
    chosen = _run(vm1, "a")  # the zip came back without the training-period model
    _train(stale, "a", {**chosen, "lr": 0.5}, at="2027-01-03T00:00:00+00:00")  # newer, other settings
    plan = adopt.plan_model("a", [vm1, stale], VERSION, 10)
    assert not plan.complete and "refit-train" in plan.problems[0] and "other settings" in plan.problems[0]

    _train(vm2, "a", chosen, at="2027-01-02T09:00:00+00:00", refit=True)  # fitted again from the settings
    plan = adopt.plan_model("a", [vm1, stale, vm2], VERSION, 10)
    assert plan.complete and plan.run_source == vm1 and plan.train_source == vm2
    assert adopt.main(["--models", "a", "--dest", str(dest), "--apply", str(vm1), str(stale), str(vm2)]) == 0
    assert _served(dest, "a") == b"served vm1"
    assert (dest / "artifacts/models_train/a/weights.bin").read_bytes() == b"train vm2"


@pytest.mark.parametrize(
    ("how", "said"),
    [
        ({"best_epoch": 5}, "holds the weights of epoch 5, the settings chose 3"),
        ({"best_metric": 0.02}, "the best epoch of another run"),
    ],
)
def test_a_training_period_model_of_another_fit_is_refused(adopt, tmp_path, how, said):
    """The tuning run's own model is known by its best epoch and the validation score it recorded."""
    vm = tmp_path / "vm1"
    _train(vm, "a", _run(vm, "a"), **how)
    plan = adopt.plan_model("a", [vm], VERSION, 10)
    assert not plan.complete and said in plan.problems[0]


def test_a_validation_row_of_another_fit_is_refused(adopt, tmp_path):
    vm = tmp_path / "vm1"
    _train(vm, "a", _run(vm, "a"))
    row_path = vm / "artifacts/eval/val/a.json"
    row = json.loads(row_path.read_text())
    row["params"]["epochs"] = 3  # a row written by a refit next to the tuning run's model
    row_path.write_text(json.dumps(row))
    plan = adopt.plan_model("a", [vm], VERSION, 10)
    assert not plan.complete and "the validation row has other settings" in plan.problems[0]


def test_the_newest_complete_tuning_wins(adopt, tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    _train(old, "a", _run(old, "a", lr=0.01, tuned_at="2027-01-01T00:00:00+00:00"))
    _train(new, "a", _run(new, "a", lr=0.02, tuned_at="2027-01-02T00:00:00+00:00"))
    plan = adopt.plan_model("a", [new, old], VERSION, 10)
    assert plan.complete and plan.run_source == new and plan.train_source == new


def test_one_unready_model_stops_everything(adopt, dest, tmp_path, capsys):
    vm = tmp_path / "vm1"
    _train(vm, "a", _run(vm, "a"))
    _run(vm, "b")  # no training-period model for b
    assert adopt.main(["--models", "a,b", "--dest", str(dest), "--apply", str(vm)]) == 1
    out = capsys.readouterr().out
    assert "a                ok" in out and "b                NOT READY" in out and "nothing copied" in out
    assert _served(dest, "a") == b"served checkout" and not (dest / "artifacts/backup").exists()


@pytest.mark.parametrize(
    ("damage", "said"),
    [
        ("few_trials", "4 trial(s) of a budget of 4, 10 asked"),
        ("other_dataset", "settings are for dataset zzz"),
        ("other_test_score", "recorded test score is not the test row's"),
        ("other_served_settings", "the served model has other settings"),
        ("served_on_train", "not validation"),
        ("not_the_best_trial", "validation score is not the best trial's"),
    ],
)
def test_pieces_that_do_not_belong_together_are_refused(adopt, tmp_path, damage, said):
    vm = tmp_path / "vm1"
    chosen = _run(vm, "a", trials=4 if damage == "few_trials" else 10)
    _train(vm, "a", chosen)
    cfg_path = vm / "configs/models/a.yaml"
    model_path = vm / "artifacts/models/a/model.json"
    cfg, saved = yaml.safe_load(cfg_path.read_text()), json.loads(model_path.read_text())
    if damage == "other_dataset":
        cfg["dataset_version"] = "zzz"
    elif damage == "other_test_score":
        saved["meta"]["test_ndcg10"] = 0.5
    elif damage == "other_served_settings":
        saved["params"]["lr"] = 0.9
    elif damage == "served_on_train":
        saved["meta"]["trained_upto"] = "train"
    elif damage == "not_the_best_trial":
        cfg["validation_score"] = 0.01
    cfg_path.write_text(yaml.safe_dump(cfg))
    model_path.write_text(json.dumps(saved))
    plan = adopt.plan_model("a", [vm], VERSION, 10)
    assert not plan.complete and said in plan.problems[0]
