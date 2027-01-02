"""`scripts/compare_rows.py`: the test rows of two runs, side by side."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def rows():
    spec = importlib.util.spec_from_file_location("compare_rows", ROOT / "scripts" / "compare_rows.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["compare_rows"] = module
    spec.loader.exec_module(module)
    return module


def _save(folder: Path, model: str, ndcg: float, n_users: int = 100, half: float | None = 0.001) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    metric = {"value": ndcg}
    if half is not None:
        metric |= {"ci_low": ndcg - half, "ci_high": ndcg + half}
    (folder / f"{model}.json").write_text(json.dumps({"n_users": n_users, "metrics": {"ndcg@10": metric}}))


def test_digits_of_agreement(rows):
    assert rows.agree_digits(0.008150, 0.008150) == 6
    assert rows.agree_digits(0.008153, 0.008151) == 5
    assert rows.agree_digits(0.0124, 0.0111) == 2
    assert rows.agree_digits(0.5, 0.9) == 0


def test_rows_are_compared_model_by_model(rows, tmp_path, monkeypatch, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    _save(a, "rp3beta", 0.0081)
    _save(b, "rp3beta", 0.0081)
    _save(a, "sasrec", 0.0124)
    _save(b, "sasrec", 0.0111)  # outside [0.0114, 0.0134]
    _save(a, "bpr", 0.0078)
    _save(b, "bpr", 0.0080, n_users=50)
    _save(a, "ease", 0.0075)  # only in A
    _save(b, "als", 0.0062)  # only in B
    entries = {e["model"]: e for e in rows.compare(rows.load(a), rows.load(b), ("ndcg@10", "recall@10"))}
    assert set(entries) == {"rp3beta", "sasrec", "bpr"}
    assert (entries["rp3beta"]["digits"], entries["rp3beta"]["inside"]) == (6, True)
    assert entries["sasrec"]["inside"] is False
    assert entries["bpr"]["same_users"] is False

    monkeypatch.setattr(sys, "argv", ["compare_rows.py", str(a), str(b)])
    assert rows.main() == 1
    out = capsys.readouterr().out
    assert "| `sasrec` | ndcg@10 | 0.012400 [0.0114, 0.0134] | 0.011100 | 2 places | **no** |" in out
    assert "| `bpr` | ndcg@10 | 0.007800 [0.0068, 0.0088] | 0.008000 | 3 places | yes (other users) |" in out
    assert "only in A: ease" in out
    assert "only in B: als" in out
    assert "3 models compared; outside A's interval: sasrec" in out

    monkeypatch.setattr(sys, "argv", ["compare_rows.py", str(a), str(b), "--models", "rp3beta"])
    assert rows.main() == 0
    assert "1 models compared; every value of B is inside A's interval" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["compare_rows.py", str(a), str(tmp_path / "none")])
    assert rows.main() == 2


def test_a_row_without_an_interval_is_said_to_have_none(rows, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _save(a, "popular", 0.004, half=None)
    _save(b, "popular", 0.004)
    (entry,) = rows.compare(rows.load(a), rows.load(b), ("ndcg@10",))
    assert entry["inside"] is None
    assert "no interval" in rows.table([entry])
