"""The steps of the two pipelines, as plain functions.

Each step calls the same library function its `reco ...` command calls, so a pipeline run and a run
by hand produce the same files. Nothing here imports Dagster: the steps are tested on their own,
and `definitions.py` wraps them as assets.

    model refresh   validate the dataset -> retrain the cheap models -> leaderboard and cards ->
                    promotion gate -> exports for the models the gate did not fail -> register
    event loop      drain the stream into the lake -> dbt models and tests -> feature store

What a step does *not* do is stated where it matters: the dataset step validates the processed
files against their manifest (building them from the 26 GB of raw files is `reco data ...`, hours
of streaming); the registry step registers versions and seeds missing champions, and never moves an
alias (promotion is a decision, `reco ops registry promote`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from reco import config

# The models a scheduled refresh retrains: closed-form or counting models that fit in seconds to a
# few minutes on a CPU. Neural models are trained by `reco train ...` (GPU) and are not refreshed here.
CHEAP_MODELS: tuple[str, ...] = (
    "popular",
    "trending",
    "category_popular",
    "copurchase",
    "itemknn",
    "rp3beta",
)
LAST_GATE = "last_refresh.json"  # written next to the gate's measurements: what the last run decided


# ---------------------------------------------------------------------------------------
# model refresh
# ---------------------------------------------------------------------------------------


def validate_dataset(root: Path | None = None) -> dict[str, Any]:
    """Check every processed file against the manifest written when the dataset was built: present,
    the recorded size, the recorded SHA-256. Raises on the first kind of mismatch found."""
    root = Path(root or config.PROCESSED)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"no manifest under {root}: build the dataset first (`reco data ...`)")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems: list[str] = []
    total = 0
    for name, want in sorted(manifest.get("files", {}).items()):
        path = root / name
        if not path.is_file():
            problems.append(f"{name}: missing")
            continue
        size = path.stat().st_size
        total += size
        if size != int(want["bytes"]):
            problems.append(f"{name}: {size} bytes, the manifest says {want['bytes']}")
            continue
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != want["sha256"]:
            problems.append(f"{name}: contents differ from the manifest")
    version = hashlib.sha256(
        "".join(v["sha256"] for v in manifest.get("files", {}).values()).encode()
    ).hexdigest()[: len(str(manifest.get("dataset_version", "")))]
    if version != manifest.get("dataset_version"):
        problems.append("dataset_version does not follow from the file hashes")
    if problems:
        raise ValueError("the processed dataset does not match its manifest: " + "; ".join(problems))
    return {
        "dataset_version": manifest["dataset_version"],
        "files": len(manifest.get("files", {})),
        "bytes": total,
        "departments": len(manifest.get("sources", {})),
    }


def refresh_models(
    models: list[str] | tuple[str, ...] = CHEAP_MODELS, max_users: int | None = 50_000, ds: Any | None = None
) -> list[dict[str, Any]]:
    """Refit each model with its tuned parameters, score validation and test, save the served
    artifact (`reco eval run`). One row per model."""
    from reco.data.store import Dataset
    from reco.eval import runner
    from reco.eval.zoo import ZOO

    unknown = [m for m in models if m not in ZOO]
    if unknown:
        raise KeyError(f"unknown model(s): {', '.join(unknown)}")
    ds = ds or Dataset.load()
    rows = []
    for name in models:
        out = runner.run_final(name, ds, also_val=True, max_users=max_users)
        test, val = out["test"].metrics, out["val"].metrics
        rows.append(
            {
                "model": name,
                "val_ndcg@10": round(val["ndcg@10"]["value"], 5),
                "test_ndcg@10": round(test["ndcg@10"]["value"], 5),
                "test_recall@10": round(test["recall@10"]["value"], 5),
                "test_coverage@10": round(test["coverage@10"]["value"], 4),
                "dataset_version": ds.version,
            }
        )
    return rows


def build_reports(dataset_version: str = "") -> dict[str, str]:
    """Rebuild the leaderboard documents and the model cards from the stored rows."""
    from reco.eval import cards, runner

    note = (
        "Global temporal split. Full-catalog ranking, seen items excluded, no sampled negatives. Validation "
        "rows are fitted on train; test rows are fitted on train plus validation."
    )
    paths = runner.build_leaderboard(dataset_version, _split_note() or note)
    out = {f"leaderboard_{split}": str(path) for split, path in paths.items()}
    out["model_cards"] = str(cards.write(dataset_version))
    return out


def _split_note() -> str | None:
    """The leaderboard's own wording (`reco eval leaderboard`), when the split file is there."""
    from datetime import UTC, datetime

    path = config.PROCESSED / "split.json"
    if not path.is_file():
        return None
    split = json.loads(path.read_text(encoding="utf-8"))

    def day(ms: int) -> str:
        return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%d")

    return (
        f"Global temporal split. Train: before {day(split['t_val_ms'])}. Validation: {day(split['t_val_ms'])} to "
        f"{day(split['t_test_ms'])}. Test: from {day(split['t_test_ms'])}. Full-catalog ranking, seen items excluded, "
        "no sampled negatives. Validation rows are fitted on train; test rows are fitted on train plus validation. "
        "Every row states how many users it was scored on; all models share one fixed-seed sample of users."
    )


def gate_models(
    models: list[str] | tuple[str, ...], surface: str = "home_for_you", dataset_version: str = ""
) -> dict[str, Any]:
    """The promotion gate for the refreshed models, and the gate page for every model with a test
    row. Writes what was decided to artifacts/ops/gate/last_refresh.json for the steps after it."""
    from reco.ops import gate as g
    from reco.ops.labdoc import write_document
    from reco.serving.policy import load_policies

    cfg = g.load_config()
    rows = g.load_rows()
    champion, how = g.champion_model(
        cfg, load_policies(profile=config.local_setting("RECO_PROFILE") or None), surface
    )
    verdicts = {name: g.check(name, rows, cfg, champion) for name in models}
    everyone = [g.check(name, rows, cfg, champion) for name in sorted(rows)]
    page = write_document(g.lab_document(everyone, rows, cfg, champion, how, dataset_version))
    champion_verdict = g.check(champion, rows, cfg, champion).verdict if champion else None
    decided = {
        "surface": surface,
        "champion": champion,
        "champion_how": how,
        "champion_verdict": champion_verdict,
        "verdicts": {name: v.verdict for name, v in verdicts.items()},
        "failed_rules": {
            name: [r.rule for r in v.rules if r.state == g.FAIL]
            for name, v in verdicts.items()
            if not v.passed
        },
        "may_publish": sorted(name for name, v in verdicts.items() if v.verdict != g.FAIL),
        "dataset_version": dataset_version,
        "page": str(page),
    }
    g.MEASURED_DIR.mkdir(parents=True, exist_ok=True)
    (g.MEASURED_DIR / LAST_GATE).write_text(json.dumps(decided, indent=1), encoding="utf-8", newline="\n")
    return decided


def last_gate() -> dict[str, Any] | None:
    from reco.ops import gate as g

    path = g.MEASURED_DIR / LAST_GATE
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def export_models(
    models: list[str] | tuple[str, ...], k: int = 100, check_items: int = 200
) -> list[dict[str, Any]]:
    """For each model that scores from a history: precompute its item-to-item table and verify the
    table against the model it came from. Models that ignore the history have no such table."""
    from reco.models import load_model
    from reco.serving import export

    rows = []
    for name in models:
        source = load_model(export.MODEL_DIR / name)
        if not source.uses_history:
            rows.append(
                {"model": name, "exported": None, "note": "ignores the history: no item-to-item table"}
            )
            continue
        made = export.export_topk(name, k=k)
        checked = verify_topk(name, sample=check_items)
        if checked["mismatches"]:
            raise RuntimeError(
                f"{made['model']}: {checked['mismatches']} of {checked['items']} checked items disagree with {name}"
            )
        rows.append(
            {"model": name, "exported": made["model"], "mb": made["mb"], "nnz": made["nnz"], **checked}
        )
    return rows


def verify_topk(name: str, sample: int = 200, top: int = 10, seed: int = 0) -> dict[str, int]:
    """Does the exported table rank an item's neighbours as the model itself does? For a sample of
    items, the table's first `top` neighbours must be the model's, in the model's order."""
    import numpy as np

    from reco.models import load_model
    from reco.models.base import HistoryBatch
    from reco.serving import export

    source = load_model(export.MODEL_DIR / name)
    table = load_model(export.MODEL_DIR / f"{name}_i2i")
    rng = np.random.default_rng(seed)
    items = rng.choice(source.n_items, size=min(sample, source.n_items), replace=False)
    mismatches = 0
    for item in items:
        batch = HistoryBatch(items=[np.array([item], dtype=np.int32)])
        want = np.array(source.score(batch)[0], dtype=np.float64, copy=True)
        got = np.array(table.score(batch)[0], dtype=np.float64, copy=True)
        for scores in (want, got):
            scores[~np.isfinite(scores)] = -np.inf
            scores[item] = -np.inf
        # the model's order with ties broken by the lower item index, as the exporter does
        want_top = np.lexsort((np.arange(len(want)), -want))[:top]
        got_top = np.lexsort((np.arange(len(got)), -got))[:top]
        usable = np.isfinite(want[want_top])  # an item with fewer than `top` neighbours
        mismatches += int(not np.array_equal(want_top[usable], got_top[usable]))
    return {"items": len(items), "mismatches": mismatches}


def publish(registry: Any | None = None, uri: str | None = None) -> list[dict[str, Any]]:
    """Register the current configuration of every surface's default policy, and point `champion`
    at it where a surface has no champion yet. Existing aliases are left where they are."""
    from reco.ops import registry as r
    from reco.serving.policy import load_policies

    return r.seed_champions(
        registry or r.Registry(uri), load_policies(profile=config.local_setting("RECO_PROFILE") or None)
    )


# ---------------------------------------------------------------------------------------
# event loop
# ---------------------------------------------------------------------------------------


def drain_stream(
    bootstrap: str = "127.0.0.1:9092", idle_exit_s: float = 5.0, lake_root: Path | None = None
) -> dict[str, Any]:
    """Write what is waiting on the stream into the lake, then stop. Without a reachable broker the
    lake is left as it is and the answer says so: the models after this step still run on it."""
    from reco.stream.lake import LakeWriter
    from reco.stream.worker import KafkaSource, StreamWorker, broker_reachable

    lake = LakeWriter(lake_root)
    out: dict[str, Any] = {"broker": bootstrap, "reachable": broker_reachable(bootstrap)}
    if out["reachable"]:
        worker = StreamWorker(KafkaSource(bootstrap), lake)
        totals = worker.run(idle_exit_s=idle_exit_s)
        out.update(
            messages=totals.records, rows=totals.rows, files=len(totals.files), unreadable=totals.unreadable
        )
    out["lake"] = lake.summary()
    return out


def build_warehouse(lake_root: Path | None = None, warehouse: Path | None = None) -> dict[str, Any]:
    """`dbt build`: the models over the lake and their tests. Raises when a model or a test fails."""
    from reco.stream.models import run_models

    result = run_models(lake_root, warehouse)
    failed = [n["name"] for n in result["nodes"] if n["status"] not in ("success", "pass")]
    if not result["success"]:
        raise RuntimeError("dbt build failed: " + (", ".join(failed) or str(result["error"])))
    return {
        "warehouse": result["warehouse"],
        "models": sum(n["type"] == "model" for n in result["nodes"]),
        "tests": sum(n["type"] == "test" for n in result["nodes"]),
        "seconds": round(sum(n["seconds"] for n in result["nodes"]), 1),
    }


def refresh_features(
    warehouse: Path | None = None, repo_dir: Path | None = None, online: str = "sqlite"
) -> dict[str, Any]:
    """Export the two feature tables, register the definitions and load the online store."""
    from reco.features import store as fs
    from reco.stream.models import WAREHOUSE

    repo_dir = Path(repo_dir or fs.FEAST_DIR)
    written = fs.export_feature_tables(Path(warehouse or WAREHOUSE), repo_dir / "data")
    store = fs.open_store(repo_dir, online=online)
    fs.apply(store, repo_dir / "data")
    start, end = fs.materialize(store)
    return {
        "views": sorted(written),
        "online": online,
        "window_start": start.isoformat(timespec="seconds"),
        "window_end": end.isoformat(timespec="seconds"),
    }
