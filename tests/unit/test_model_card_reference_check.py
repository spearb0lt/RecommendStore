"""The GRU4Rec model card shows the comparison with the official implementation once it was run."""

from __future__ import annotations

import json

from reco.eval import cards, runner


def _metric(value: float) -> dict[str, float]:
    return {"value": value, "ci_low": value - 0.001, "ci_high": value + 0.001}


def _result(name: str) -> dict:
    return {
        "model": name,
        "family": "sequential",
        "n_users": 100,
        "metrics": {"ndcg@10": _metric(0.011), "recall@10": _metric(0.017)},
        "slices": {},
        "params": {},
    }


def _check() -> dict:
    row = {"n_users": 100, "metrics": {"ndcg@10": _metric(0.009), "recall@10": _metric(0.015)}}
    return {
        "official_repo": "https://example.invalid/official",
        "caveat": "Tuned elsewhere.",
        "tried": [{"paramfile": "a_best", "val": row}, {"paramfile": "b_best", "val": row}],
        "chosen": "a_best",
        "official_test": row,
        "ours_test": {"n_users": 100, "metrics": {"ndcg@10": _metric(0.011), "recall@10": _metric(0.017)}},
        "verdict": "this project's GRU4Rec is ahead (1.22 of the official score; the intervals do not overlap)",
    }


def test_reference_check_appears_only_on_the_gru4rec_card(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "EVAL_DIR", tmp_path / "eval")
    monkeypatch.setattr(runner, "MODEL_DIR", tmp_path / "models")
    (tmp_path / "eval" / "test").mkdir(parents=True)
    for name in ("gru4rec", "sasrec"):
        (tmp_path / "eval" / "test" / f"{name}.json").write_text(json.dumps(_result(name)))

    def titles(name: str) -> list[str]:
        return [b.get("title", "") for b in cards.card(name)["blocks"]]

    wanted = "Checked against the official implementation (test)"
    assert wanted not in titles("gru4rec")  # the check has not been run yet

    (tmp_path / "eval" / "checks").mkdir()
    (tmp_path / "eval" / "checks" / "gru4rec_official.json").write_text(json.dumps(_check()))
    assert wanted in titles("gru4rec")
    assert wanted not in titles("sasrec")

    block = next(b for b in cards.card("gru4rec")["blocks"] if b.get("title") == wanted)
    assert [r["model"] for r in block["rows"]] == [
        "This project's GRU4Rec (served)",
        "Official GRU4Rec, settings a_best",
    ]
    assert block["rows"][1]["ndcg"]["value"] == 0.009
    assert "this project's GRU4Rec is ahead" in block["caption"]
    assert "a_best (validation NDCG@10 0.0090), b_best" in block["caption"]
    assert "not part of this repository" in block["caption"]

    noted = {**_check(), "ours_note": "This project's row is newer than the official one."}
    (tmp_path / "eval" / "checks" / "gru4rec_official.json").write_text(json.dumps(noted))
    block = next(b for b in cards.card("gru4rec")["blocks"] if b.get("title") == wanted)
    assert "This project's row is newer than the official one. Official code:" in block["caption"]
