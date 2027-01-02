"""`scripts/stale_numbers.py`: after a rebuild, the hand-written lines that still show a replaced value."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def stale():
    spec = importlib.util.spec_from_file_location("stale_numbers", ROOT / "scripts" / "stale_numbers.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["stale_numbers"] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(obj if isinstance(obj, str) else json.dumps(obj), encoding="utf-8")


def _row(ndcg: float, low: float, slice_ndcg: float = 0.02, lr: float = 0.001) -> dict:
    return {
        "n_users": 50000,
        "seconds": 0.0119,
        "params": {"lr": lr},
        "metrics": {"ndcg@10": {"value": ndcg, "ci_low": low}},
        "slices": {"history_1_4": {"ndcg@10": {"value": slice_ndcg}}},
    }


@pytest.fixture
def tree(tmp_path):
    """A checkout whose GRU4Rec was tuned again (0.0112 -> 0.0119), with the backup beside it."""
    backup = tmp_path / "artifacts" / "backup" / "before-tuning"
    _write(backup / "artifacts/eval/test/gru4rec.json", _row(0.0112, 0.0106, slice_ndcg=0.0301, lr=0.0005))
    _write(tmp_path / "artifacts/eval/test/gru4rec.json", _row(0.0119, 0.0106, slice_ndcg=0.0333, lr=0.0027))
    _write(tmp_path / "artifacts/eval/test/bpr.json", _row(0.0112, 0.0101))  # another model's current 0.0112
    study = {"rows": [{"label": "Merged", "ndcg": 0.0092}, {"label": "Best neural", "ndcg": 0.0110}]}
    _write(backup / "derived/artifacts/eval/ablation.json", study)
    moved = {"rows": [{"label": "Best neural", "ndcg": 0.0125}, {"label": "Merged", "ndcg": 0.0092}]}
    _write(tmp_path / "artifacts/eval/ablation.json", moved)
    return tmp_path, backup


def test_only_values_whose_printed_form_changed_are_found(stale, tree):
    checkout, backup = tree
    found = {
        (c.source, c.where, c.old, c.new) for c in stale.changes(backup, checkout, frozenset({"slices"}))
    }
    assert found == {
        ("artifacts/eval/test/gru4rec.json", "metrics.ndcg@10.value", "0.0112", "0.0119"),
        ("artifacts/eval/test/gru4rec.json", "metrics.ndcg@10.value", "0.011", "0.012"),
        # the rows of a study are matched by their label, not by their place in the list
        ("artifacts/eval/ablation.json", "rows[Best neural].ndcg", "0.0110", "0.0125"),
        (
            "artifacts/eval/ablation.json",
            "rows[Best neural].ndcg",
            "0.011",
            "0.013",
        ),  # 0.0125 prints as 0.013
    }
    with_slices = stale.changes(backup, checkout)
    assert any(c.where == "slices.history_1_4.ndcg@10.value" and c.old == "0.0301" for c in with_slices)
    assert not any("params" in c.where or "seconds" in c.where for c in with_slices)


def test_a_value_is_not_a_part_of_a_longer_number(stale):
    text = "Version 0.0112.5 and 10.0112 and 0.01125, then 0.0112 and 0.135."
    assert stale.NUMBER.findall(text) == ["0.0112", "0.135"]


def _kinds(stale, checkout: Path, backup: Path) -> dict[tuple[str, int, str], str]:
    skip = frozenset({"slices"})
    everything = set().union(*stale.current_values(checkout).values(), set())
    hits = stale.find(
        stale.hand_written(checkout),
        stale.changes(backup, checkout, skip),
        stale.current_values(checkout, skip),
        everything,
    )
    return {(Path(str(h["doc"])).name, int(h["line"]), str(h["old"])): str(h["kind"]) for h in hits}


def test_lines_are_classed_by_what_they_name(stale, tree):
    checkout, backup = tree
    _write(
        checkout / "README.md",
        "\n".join(
            [
                "| `gru4rec` | 0.0112 [0.0106, 0.0118] |",  # 1: the old value beside the model's name
                "| `bpr` | 0.0112 |",  # 2: the same digits, current for another model
                "The recurrent model, GRU4Rec,",  # 3
                "reaches 0.0112 on the test period.",  # 4: the name is on the line above
                "",
                "",
                "Version 0.0112.5 and 10.0112 are not values, and this 0.0112 names nothing.",  # 7
                "",
                "",
                "Somewhere a 0.0110 without any name.",  # 10: no longer a value of any file
                "",
                "",
                "The best neural retriever alone has 0.0110.",  # 13: a study row, named by its label
            ]
        ),
    )
    _write(checkout / "docs/model-cards.md", "<!-- Do not edit by hand -->\n`gru4rec` 0.0112\n")
    assert _kinds(stale, checkout, backup) == {
        ("README.md", 1, "0.0112"): "named",
        ("README.md", 4, "0.0112"): "near",
        ("README.md", 10, "0.0110"): "unnamed",
        ("README.md", 13, "0.0110"): "named",
    }


def test_digits_the_model_still_has_are_marked_uncertain(stale, tree):
    checkout, backup = tree
    row = _row(0.0119, 0.0112)  # the interval's lower bound is now what the score was
    _write(checkout / "artifacts/eval/test/gru4rec.json", row)
    _write(checkout / "README.md", "| `gru4rec` | 0.0112 |\n")
    assert _kinds(stale, checkout, backup) == {("README.md", 1, "0.0112"): "named?"}


def test_the_command_lists_the_lines_and_fails_on_a_named_one(stale, tree, monkeypatch, capsys):
    checkout, backup = tree
    _write(checkout / "README.md", "| `gru4rec` | 0.0112 |\n")
    monkeypatch.setattr(sys, "argv", ["stale_numbers.py", "--checkout", str(checkout)])
    assert stale.main() == 1
    out = capsys.readouterr().out
    assert (
        "README.md:1: 0.0112 [named] artifacts/eval/test/gru4rec.json metrics.ndcg@10.value is now 0.0119"
        in out
    )
    _write(checkout / "README.md", "| `gru4rec` | 0.0119 |\n")
    assert stale.main() == 0
    assert "old values still shown: 0 named, 0 named?, 0 near, 0 unnamed" in capsys.readouterr().out
    monkeypatch.setattr(
        sys, "argv", ["stale_numbers.py", "--checkout", str(checkout), "--backup", str(backup / "x")]
    )
    assert stale.main() == 2
