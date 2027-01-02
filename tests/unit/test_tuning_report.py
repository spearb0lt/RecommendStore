"""`reco/eval/tuning.py`: the Lab's Tuning page, from the saved search records."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reco.eval import markdown, tuning


def _search(eval_dir: Path, model: str, values: list[float], budget: int | None = None, **extra) -> None:
    folder = eval_dir / "tuning"
    folder.mkdir(parents=True, exist_ok=True)
    trials = [{"trial": i, "params": {}, "ndcg@10": v, "seconds": 60.0} for i, v in enumerate(values)]
    record = {"model": model, "n_trials": len(trials), "budget": budget or len(trials), "eval_users": 15000}
    (folder / f"{model}.json").write_text(json.dumps({**record, "trials": trials, **extra}))


def _test(eval_dir: Path, model: str, value: float, half: float = 0.0005, family: str = "sequential") -> None:
    folder = eval_dir / "test"
    folder.mkdir(parents=True, exist_ok=True)
    cell = {"value": value, "ci_low": value - half, "ci_high": value + half}
    (folder / f"{model}.json").write_text(json.dumps({"family": family, "metrics": {"ndcg@10": cell}}))


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    configs = tmp_path / "configs"
    (configs / "models").mkdir(parents=True)
    monkeypatch.setattr(tuning.config, "CONFIGS", configs)
    return tmp_path / "eval", tmp_path / "before"


def test_a_search_is_summarised_from_its_trials(dirs):
    eval_dir, before = dirs
    _search(eval_dir, "one", [0.0100, 0.0080, 0.0120])
    _test(eval_dir, "one", 0.0110)
    row = tuning.collect(eval_dir, before)["models"]["one"]
    assert (row["n_trials"], row["budget"], row["best_trial"]) == (3, 3, 2)
    assert (row["default"], row["low"], row["best"]) == (0.0100, 0.0080, 0.0120)
    assert row["gain"] == pytest.approx(0.2)
    assert row["minutes"] == pytest.approx(3.0)
    assert row["family"] == "sequential" and row["test"]["value"] == 0.0110


def test_one_trial_has_no_gain_and_failed_trials_are_not_counted(dirs):
    eval_dir, before = dirs
    _search(eval_dir, "single", [0.0100], budget=10)
    _search(eval_dir, "gappy", [0.0100, 0.0110])
    # a trial without a score (it failed) is in no count; a record with none is left out
    record = json.loads((eval_dir / "tuning" / "gappy.json").read_text())
    record["trials"].append({"trial": 2, "params": {}})
    (eval_dir / "tuning" / "gappy.json").write_text(json.dumps(record))
    (eval_dir / "tuning" / "empty.json").write_text(json.dumps({"model": "empty", "trials": []}))
    models = tuning.collect(eval_dir, before)["models"]
    assert models["single"]["gain"] is None and models["single"]["budget"] == 10
    assert models["gappy"]["n_trials"] == 2
    assert "empty" not in models


def test_rows_from_before_are_compared_only_for_models_searched_again(dirs):
    eval_dir, before = dirs
    for model, now, old in (("same", 0.0100, 0.0100), ("better", 0.0130, 0.0100), ("close", 0.0102, 0.0100)):
        _search(eval_dir, model, [0.01] * 10)
        _test(eval_dir, model, now)
        _search(before / "artifacts" / "eval", model, [0.01] * (10 if model == "same" else 1))
        _test(before / "artifacts" / "eval", model, old)
    result = tuning.collect(eval_dir, before)
    assert set(result["before"]) == {"better", "close"}
    assert result["before"]["better"] == {
        "n_trials": 1,
        "test": {"value": 0.0100, "ci_low": pytest.approx(0.0095), "ci_high": pytest.approx(0.0105)},
    }
    doc = tuning.lab_doc(result)
    rows = next(s for s in doc["data"]["sections"] if s["id"] == "test")["blocks"][0]["rows"]
    assert [(r["model"], r["trials"], r["verdict"]) for r in rows] == [
        ("better", "1 to 10", "higher, intervals apart"),
        ("close", "1 to 10", "intervals overlap"),
    ]
    assert "2 models were searched again with a larger budget; for 1 of them" in doc["data"]["summary"]


def test_the_rows_from_before_survive_the_backup(dirs, monkeypatch):
    eval_dir, before = dirs
    _search(eval_dir, "one", [0.01] * 10)
    _test(eval_dir, "one", 0.0130)
    _search(before / "artifacts" / "eval", "one", [0.01])
    _test(before / "artifacts" / "eval", "one", 0.0100)
    first = tuning.collect(eval_dir, before)
    (eval_dir / tuning.RESULT_NAME).write_text(json.dumps(first))
    again = tuning.collect(eval_dir, before / "gone")
    assert again["before"] == first["before"] and "one" in again["before"]


def test_compare_in_words():
    row = {"value": 0.010, "ci_low": 0.009, "ci_high": 0.011}
    assert tuning.compare(row, {"value": 0.0115, "ci_low": 0.0105, "ci_high": 0.0125}) == "intervals overlap"
    assert (
        tuning.compare(row, {"value": 0.013, "ci_low": 0.012, "ci_high": 0.014}) == "higher, intervals apart"
    )
    assert (
        tuning.compare(row, {"value": 0.007, "ci_low": 0.006, "ci_high": 0.008}) == "lower, intervals apart"
    )
    assert tuning.compare(row, {"value": 0.007, "ci_low": None, "ci_high": None}) == "no interval"


def test_the_page_names_unequal_budgets_and_keeps_rankers_apart(dirs):
    eval_dir, before = dirs
    for model in ("a", "b", "c"):
        _search(eval_dir, model, [0.0100] + [0.0090] * 8 + [0.0120 if model == "a" else 0.0101])
        _test(eval_dir, model, 0.0110)
    _search(eval_dir, "short", [0.0100] * 4)
    _search(eval_dir, "fixed", [0.0030], budget=10)
    _search(eval_dir, "ranker", [0.25, 0.26], sources=["a", "b"])
    _test(eval_dir, "grid", 0.0040, family="content")
    (tuning.config.CONFIGS / "models" / "grid.yaml").write_text("trials: 4\n")
    doc = tuning.lab_doc(tuning.collect(eval_dir, before))
    data = doc["data"]
    assert doc["kind"] == "tuning" and [s["id"] for s in data["sections"]] == ["search", "rankers"]
    assert data["summary"].startswith("3 of 5 models had 10 trials on the validation period.")
    assert "for 1 of them (a)." in data["summary"]
    search = data["sections"][0]
    table = next(b for b in search["blocks"] if b["type"] == "table")
    assert [r["model"] for r in table["rows"]] == ["a", "b", "c", "short", "fixed"]
    assert "ranker" not in [r["model"] for r in table["rows"]]
    note = next(b for b in search["blocks"] if b["type"] == "note")["text"]
    assert "A smaller budget: short (4 of 4)." in note
    assert "Nothing to search (no settings): fixed." in note
    assert "grid (4 settings)" in note
    bar = next(b for b in search["blocks"] if b["type"] == "bar")
    assert bar["categories"] == ["a", "b", "c", "short"]  # a single trial has nothing to compare
    assert all(len(s["values"]) == 4 for s in bar["series"])
    text = markdown.to_markdown(doc)
    assert "| a | sequential | 10 of 10 | 0.0100 | 0.0090 | 0.0120 | 20.0% | 9 | 10.0 |" in text
    assert "## The learned rankers" in text
