"""The pipelines: each step on its own, then the Dagster jobs end to end on the synthetic dataset."""

from __future__ import annotations

import hashlib
import json

import pytest

from reco.pipeline import steps

MODELS = ["popular", "itemknn", "rp3beta"]


def write_dataset(root, files: dict[str, bytes]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"files": {}, "sources": {"home": {}, "toys": {}}}
    for name, content in files.items():
        (root / name).write_bytes(content)
        manifest["files"][name] = {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    joined = "".join(v["sha256"] for v in manifest["files"].values()).encode()
    manifest["dataset_version"] = hashlib.sha256(joined).hexdigest()[:12]
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_validate_dataset_accepts_what_the_manifest_describes(tmp_path):
    write_dataset(tmp_path, {"items.parquet": b"items" * 100, "interactions.parquet": b"rows" * 500})
    found = steps.validate_dataset(tmp_path)
    assert found["files"] == 2 and found["bytes"] == 2500 and found["departments"] == 2
    assert len(found["dataset_version"]) == 12


def test_validate_dataset_refuses_missing_resized_and_altered_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        steps.validate_dataset(tmp_path / "nowhere")
    write_dataset(tmp_path, {"items.parquet": b"items" * 100, "interactions.parquet": b"rows" * 500})
    (tmp_path / "items.parquet").write_bytes(b"ITEMS" * 100)  # same size, other contents
    with pytest.raises(ValueError, match=r"items.parquet: contents differ"):
        steps.validate_dataset(tmp_path)
    (tmp_path / "items.parquet").write_bytes(b"short")
    with pytest.raises(ValueError, match=r"items.parquet: 5 bytes"):
        steps.validate_dataset(tmp_path)
    (tmp_path / "items.parquet").unlink()
    with pytest.raises(ValueError, match=r"items.parquet: missing"):
        steps.validate_dataset(tmp_path)
    write_dataset(tmp_path, {"items.parquet": b"x"})
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    manifest["dataset_version"] = "0" * 12
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="dataset_version"):
        steps.validate_dataset(tmp_path)


@pytest.fixture()
def sandbox(tiny_ds, tmp_path, monkeypatch):
    """Every folder a refresh writes to, pointed at a temp dir, and the synthetic dataset as the data."""
    import reco.data.store as store_module
    from reco import config
    from reco.eval import runner
    from reco.ops import gate, labdoc
    from reco.serving import export

    monkeypatch.setenv("RECO_TRACKING", "0")
    monkeypatch.setattr(store_module.Dataset, "load", classmethod(lambda cls, *a, **k: tiny_ds))
    processed = tmp_path / "processed"
    write_dataset(processed, {"interactions.parquet": b"synthetic"})
    monkeypatch.setattr(config, "PROCESSED", processed)
    monkeypatch.setattr(runner, "EVAL_DIR", tmp_path / "eval")
    monkeypatch.setattr(runner, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(runner, "MODEL_TRAIN_DIR", tmp_path / "models_train")
    monkeypatch.setattr(runner, "LAB_DIR", tmp_path / "lab")
    monkeypatch.setattr(labdoc, "LAB_DIR", tmp_path / "lab")
    monkeypatch.setattr(gate, "EVAL_DIR", tmp_path / "eval" / "test")
    monkeypatch.setattr(gate, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(gate, "MEASURED_DIR", tmp_path / "ops" / "gate")
    monkeypatch.setattr(export, "MODEL_DIR", tmp_path / "models")
    return tmp_path


def test_refresh_steps_in_order(sandbox):
    rows = steps.refresh_models(MODELS, max_users=None)
    assert [r["model"] for r in rows] == MODELS
    by = {r["model"]: r for r in rows}
    assert by["rp3beta"]["test_ndcg@10"] > by["popular"]["test_ndcg@10"] > 0
    assert all((sandbox / "models" / m / "model.json").is_file() for m in MODELS)
    with pytest.raises(KeyError, match="no_such_model"):
        steps.refresh_models(["no_such_model"])

    reports = steps.build_reports("synthetic")
    assert set(reports) == {"leaderboard_val", "leaderboard_test", "model_cards"}

    decided = steps.gate_models(MODELS, "home_for_you", "synthetic")
    assert decided["champion"] == "rp3beta" and decided["champion_verdict"] != "fail"
    assert decided["verdicts"]["popular"] == "fail"  # the baseline cannot beat itself by the margin
    assert "accuracy" in decided["failed_rules"]["popular"][0]
    assert decided["may_publish"] == ["itemknn", "rp3beta"]
    assert steps.last_gate() == decided and (sandbox / "lab" / "gate.json").is_file()

    exported = steps.export_models(decided["may_publish"] + ["popular"], k=20, check_items=60)
    by = {r["model"]: r for r in exported}
    assert by["popular"]["exported"] is None  # a model that ignores the history has no neighbours table
    for name in ("itemknn", "rp3beta"):
        assert (
            by[name]["exported"] == f"{name}_i2i" and by[name]["mismatches"] == 0 and by[name]["items"] == 60
        )
        assert (sandbox / "models" / f"{name}_i2i" / "model.json").is_file()


def test_verify_topk_notices_a_table_that_is_not_the_models(sandbox):
    from reco.models import load_model
    from reco.serving import export

    steps.refresh_models(["itemknn"], max_users=None)
    export.export_topk("itemknn", k=20)
    assert steps.verify_topk("itemknn", sample=40)["mismatches"] == 0
    table = load_model(sandbox / "models" / "itemknn_i2i")
    table.W = table.W[::-1].tocsr()  # every row now holds another item's neighbours
    table.save(sandbox / "models" / "itemknn_i2i")
    assert steps.verify_topk("itemknn", sample=40)["mismatches"] > 20


# --------------------------------------------------------------------------------------
# the Dagster jobs
# --------------------------------------------------------------------------------------


@pytest.fixture()
def dagster_registry(sandbox, monkeypatch):
    pytest.importorskip("dagster", reason="the pipelines need the mlops dependency group")
    pytest.importorskip("mlflow", reason="the publish step needs MLflow")
    from reco.ops import registry as R

    uri = "sqlite:///" + (sandbox / "registry.db").as_posix()
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    monkeypatch.delenv("DAGSTER_HOME", raising=False)
    monkeypatch.setattr(R, "default_uri", lambda: uri)
    return R.Registry(uri)


def steps_of(result) -> dict[str, str]:
    out = {}
    for event in result.all_events:
        if event.is_step_success:
            out[event.step_key] = "ok"
        elif event.is_step_failure:
            out[event.step_key] = "failed"
    return out


@pytest.mark.train
@pytest.mark.slow
def test_refresh_job_runs_every_step_and_registers(sandbox, dagster_registry):
    from reco.pipeline import cli
    from reco.serving.policy import SURFACES, load_policies

    result = cli.execute("refresh", cli.refresh_run_config(MODELS, 0))
    assert result.success, steps_of(result)
    assert steps_of(result) == dict.fromkeys(
        ["dataset", "trained_models", "evaluation_reports", "gate_verdicts",
         "gate_verdicts_champion_passes_gate", "serving_exports", "registry_versions"], "ok"
    )  # fmt: skip
    checks = [
        e.event_specific_data for e in result.all_events if e.event_type_value == "ASSET_CHECK_EVALUATION"
    ]
    assert len(checks) == 1 and checks[0].passed and checks[0].check_name == "champion_passes_gate"
    assert (sandbox / "models" / "rp3beta_i2i" / "model.json").is_file()
    assert not (sandbox / "models" / "popular_i2i").exists()
    book = load_policies()
    champions = {e.surface: e.policy_id for e in dagster_registry.entries() if e.alias == "champion"}
    assert champions == {s: book.default_for(s) for s in SURFACES}


@pytest.mark.train
@pytest.mark.slow
def test_a_champion_that_fails_the_gate_blocks_export_and_registry(sandbox, dagster_registry, monkeypatch):
    import dataclasses

    from reco.ops import gate
    from reco.pipeline import cli

    strict = dataclasses.replace(
        gate.load_config(), min_relative_lift=50.0
    )  # nothing beats popularity 51-fold
    monkeypatch.setattr(gate, "load_config", lambda *a, **k: strict)
    result = cli.execute("refresh", cli.refresh_run_config(MODELS, 0))
    assert not result.success
    ran = steps_of(result)
    assert ran["gate_verdicts"] == "ok" and ran["gate_verdicts_champion_passes_gate"] == "failed"
    assert "serving_exports" not in ran and "registry_versions" not in ran
    assert steps.last_gate()["champion_verdict"] == "fail"
    assert not list((sandbox / "models").glob("*_i2i"))
    assert dagster_registry.entries() == []
