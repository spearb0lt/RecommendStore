"""`scripts/results_tables.py`: the model tables of the hand-written documents, from the saved rows."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

HEADER = "| Model | Kind | NDCG@10 | 95% interval | Recall@10 | Coverage@10 | Trials |"
ALIGN = "| --- | --- | ---: | --- | ---: | ---: | ---: |"


@pytest.fixture(scope="module")
def tables():
    spec = importlib.util.spec_from_file_location("results_tables", ROOT / "scripts" / "results_tables.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["results_tables"] = module
    spec.loader.exec_module(module)
    return module


def _save(
    root: Path, model: str, ndcg: float, recall: float, coverage: float, trials: int | None = 10
) -> None:
    test = root / "artifacts" / "eval" / "test"
    test.mkdir(parents=True, exist_ok=True)
    metrics = {
        "ndcg@10": {"value": ndcg, "ci_low": ndcg - 0.0005, "ci_high": ndcg + 0.0006},
        "recall@10": {"value": recall},
        "coverage@10": {"value": coverage},
    }
    (test / f"{model}.json").write_text(json.dumps({"metrics": metrics}))
    configs = root / "configs" / "models"
    configs.mkdir(parents=True, exist_ok=True)
    if trials is not None:
        (configs / f"{model}.yaml").write_text(f"trials: {trials}\n")


def _doc(*rows: str) -> str:
    return "\n".join(["Before.", "", HEADER, ALIGN, *rows, "", "After 0.0123."])


def test_numbers_are_replaced_and_rows_sorted_again(tables, tmp_path):
    _save(tmp_path, "one", 0.01234, 0.02, 0.25, trials=10)
    _save(tmp_path, "two", 0.01238, 0.03, 0.0003, trials=4)
    doc = _doc(
        "| `one` | First kind | 0.0200 | 0.0190 to 0.0210 | 0.0300 | 0.100 | 1 |",
        "| `two` | Second kind, with a comma | 0.0100 | 0.0090 to 0.0110 | 0.0200 | 0.200 | 1 |",
    )
    out = tables.refresh(doc, HEADER, tables.TABLES["docs/report.md"][HEADER], tmp_path).split("\n")
    # both round to 0.0123 and 0.0124; the unrounded value decides the order
    assert out[4] == "| `two` | Second kind, with a comma | 0.0124 | 0.0119 to 0.0130 | 0.0300 | 0.0003 | 4 |"
    assert out[5] == "| `one` | First kind | 0.0123 | 0.0118 to 0.0129 | 0.0200 | 0.250 | 10 |"
    assert out[:4] == ["Before.", "", HEADER, ALIGN]
    assert out[6:] == ["", "After 0.0123."]


def test_a_second_pass_changes_nothing(tables, tmp_path):
    _save(tmp_path, "one", 0.02, 0.03, 0.1)
    columns = tables.TABLES["docs/report.md"][HEADER]
    once = tables.refresh(_doc("| `one` | Kind | 0 | 0 | 0 | 0 | 0 |"), HEADER, columns, tmp_path)
    assert tables.refresh(once, HEADER, columns, tmp_path) == once


def test_readme_writes_coverage_as_a_percentage(tables, tmp_path):
    header, columns = next(iter(tables.TABLES["README.md"].items()))
    _save(tmp_path, "one", 0.0159, 0.0262, 0.2349)
    doc = "\n".join(
        [header, "| --- | --- | ---: | --- | ---: | ---: |", "| `one` | ranker | 0 | 0 | 0 | 0 |"]
    )
    assert tables.refresh(doc, header, columns, tmp_path).split("\n")[2] == (
        "| `one` | ranker | 0.0159 | 0.0154 to 0.0165 | 0.0262 | 23.5% |"
    )


def test_a_row_without_a_saved_result_stops_the_run(tables, tmp_path):
    _save(tmp_path, "one", 0.02, 0.03, 0.1)
    doc = _doc("| `one` | Kind | 0 | 0 | 0 | 0 | 0 |", "| `gone` | Kind | 0 | 0 | 0 | 0 | 0 |")
    with pytest.raises(SystemExit, match="gone is in a table and has no saved test row"):
        tables.refresh(doc, HEADER, tables.TABLES["docs/report.md"][HEADER], tmp_path)


def test_a_missing_trial_count_stops_the_run(tables, tmp_path):
    _save(tmp_path, "one", 0.02, 0.03, 0.1, trials=None)
    with pytest.raises(SystemExit, match="states no `trials`"):
        tables.refresh(
            _doc("| `one` | Kind | 0 | 0 | 0 | 0 | 0 |"),
            HEADER,
            tables.TABLES["docs/report.md"][HEADER],
            tmp_path,
        )


def test_a_missing_table_stops_the_run(tables, tmp_path):
    with pytest.raises(SystemExit, match="table header not found"):
        tables.refresh("No table here.", HEADER, tables.TABLES["docs/report.md"][HEADER], tmp_path)


def test_the_checkout_documents_have_both_tables(tables):
    for doc, found in tables.TABLES.items():
        lines = (ROOT / doc).read_text(encoding="utf-8").split("\n")
        for header in found:
            assert header in lines, f"{doc} lost the table this script refreshes"
