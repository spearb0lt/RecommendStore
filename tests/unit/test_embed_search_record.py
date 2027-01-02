"""The grid a content model tries is saved in the layout of the other searches (`reco/train/embed.py`)."""

from __future__ import annotations

import json

import pytest

from reco.eval import tuning
from reco.train import embed

pytestmark = pytest.mark.train


def test_a_content_model_grid_is_recorded_in_the_same_layout(tmp_path, monkeypatch):
    """`reco/train/embed.py` writes the grid it tried; the page reads it like any other search."""
    configs = tmp_path / "configs"
    (configs / "models").mkdir(parents=True)
    monkeypatch.setattr(tuning.config, "CONFIGS", configs)
    eval_dir, before = tmp_path / "eval", tmp_path / "before"
    monkeypatch.setattr(embed.config, "ARTIFACTS", eval_dir.parent)
    trials = [
        {"trial": i, "params": {"recency_decay": d, "l2_normalize": True}, "ndcg@10": v, "seconds": 1.0}
        for i, (d, v) in enumerate(zip(embed.RECENCY_GRID, (0.0040, 0.0044, 0.0047, 0.0043), strict=True))
    ]
    embed._save_search("text_emb", trials, 15000, "abc")
    record = json.loads((eval_dir / "tuning" / "text_emb.json").read_text())
    assert record["search"] == "grid" and record["best"]["params"]["recency_decay"] == embed.RECENCY_GRID[2]
    assert (record["n_trials"], record["budget"]) == (4, len(embed.RECENCY_GRID))
    cell = {"value": 0.0043, "ci_low": 0.0040, "ci_high": 0.0047}
    (eval_dir / "test").mkdir()
    (eval_dir / "test" / "text_emb.json").write_text(
        json.dumps({"family": "content", "metrics": {"ndcg@10": cell}})
    )
    result = tuning.collect(eval_dir, before)
    row = result["models"]["text_emb"]
    assert row["grid"] and row["best_trial"] == 2 and row["gain"] == pytest.approx(0.0047 / 0.0040 - 1)
    assert result["unrecorded"] == []
    note = next(b for b in tuning.lab_doc(result)["data"]["sections"][0]["blocks"] if b["type"] == "note")
    assert "A fixed grid over one setting, not random draws: text_emb." in note["text"]
