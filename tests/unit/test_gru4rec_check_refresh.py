"""`reco train check-gru4rec --ours-only`: this project's side of the saved check follows the model."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from reco.train import official_gru4rec as check


def _metric(value: float) -> dict[str, float]:
    return {"value": value, "ci_low": value - 0.0005, "ci_high": value + 0.0005}


@pytest.fixture
def saved(tmp_path):
    """A saved check made with an older model, the new model and its test row."""
    out = tmp_path / "checks" / "gru4rec_official.json"
    out.parent.mkdir()
    out.write_text(
        json.dumps(
            {
                "dataset_version": "v1",
                "chosen": "some_paramfile",
                "tried": [{"paramfile": "some_paramfile"}],
                "official_test": {"n_users": 500, "metrics": {"ndcg@10": _metric(0.0102)}},
                "ours_test": {"n_users": 500, "metrics": {"ndcg@10": _metric(0.0105)}},
                "ours_params": {"hidden": 192, "epochs": 4},
                "verdict": "the two are not separated (ratio 1.03; the intervals overlap)",
            }
        )
    )
    params = {"hidden": 256, "epochs": 4}
    model = tmp_path / "models" / "gru4rec"
    model.mkdir(parents=True)
    (model / "model.json").write_text(json.dumps({"params": params}))
    row = tmp_path / "test" / "gru4rec.json"
    row.parent.mkdir()
    row.write_text(
        json.dumps(
            {
                "split": "test",
                "n_users": 500,
                "params": params,
                "metrics": {"ndcg@10": _metric(0.0119), "recall@10": _metric(0.0188), "hr@10": _metric(0.02)},
            }
        )
    )
    return SimpleNamespace(out=out, row=row, model=model, ds=SimpleNamespace(version="v1"))


def test_our_side_is_taken_from_the_test_row_and_the_official_side_is_kept(saved):
    before = json.loads(saved.out.read_text())
    result = check.refresh_ours(saved.ds, out_path=saved.out, test_row=saved.row, ours_dir=saved.model)
    after = json.loads(saved.out.read_text())
    assert after == result
    assert after["official_test"] == before["official_test"] and after["tried"] == before["tried"]
    assert after["ours_test"]["metrics"]["ndcg@10"]["value"] == 0.0119
    assert set(after["ours_test"]["metrics"]) == {"ndcg@10", "recall@10"}  # the check's own columns
    assert after["ours_params"] == {"hidden": 256, "epochs": 4}
    assert "this project's GRU4Rec is ahead" in after["verdict"] and "ours_refreshed_at" in after
    assert "did not have the same tuning budget" in after["ours_note"]  # said where the verdict is read


@pytest.mark.parametrize(
    ("damage", "said"),
    [
        ("other_dataset", "the saved check is of dataset v1, not v2"),
        ("other_model", "is not the test row of the model"),
        ("validation_row", "is not the test row of the model"),
        ("other_users", "the test row has 400 users, the official model was scored on 500"),
    ],
)
def test_a_row_that_does_not_belong_is_refused_and_the_check_stays(saved, damage, said):
    row = json.loads(saved.row.read_text())
    if damage == "other_dataset":
        saved.ds.version = "v2"
    elif damage == "other_model":
        row["params"]["hidden"] = 192
    elif damage == "validation_row":
        row["split"] = "val"
    elif damage == "other_users":
        row["n_users"] = 400
    saved.row.write_text(json.dumps(row))
    before = saved.out.read_text()
    with pytest.raises(ValueError, match=said):
        check.refresh_ours(saved.ds, out_path=saved.out, test_row=saved.row, ours_dir=saved.model)
    assert saved.out.read_text() == before
