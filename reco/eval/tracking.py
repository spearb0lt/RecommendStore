"""Experiment tracking with MLflow, kept optional.

Runs are logged to a local SQLite store, `artifacts/mlflow.db`, with run files under
`artifacts/mlartifacts`, unless `MLFLOW_TRACKING_URI` points at a server (the `mlops` Compose profile
starts one). MLflow 3 refuses the old `./mlruns` file store, so the database is the local default. MLflow belongs to the training dependencies;
where it is not installed, or when logging fails, the run goes on and nothing is recorded: a
tracking problem must never cost a training run.
"""

from __future__ import annotations

import os
import re
from typing import Any

from reco import config

EXPERIMENT = "recommendstore"


def _key(name: str) -> str:
    """MLflow metric and parameter names allow letters, digits, and `_ - . / space` only."""
    return re.sub(r"[^0-9A-Za-z_\-./ ]", "_", name.replace("@", "_at_"))


def _local_uri() -> str:
    config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    return "sqlite:///" + (config.ARTIFACTS / "mlflow.db").resolve().as_posix()


def tracking_uri() -> str:
    # MLflow copies the URI it is given into MLFLOW_TRACKING_URI, so "is this the local store" is
    # decided by comparing with the local URI, not by whether the variable is set.
    return os.environ.get("MLFLOW_TRACKING_URI") or _local_uri()


def _use_experiment(mlflow: Any, uri: str) -> None:
    """Select the experiment, creating it with its files under `artifacts/` when the store is local."""
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        location = (config.ARTIFACTS / "mlartifacts").resolve().as_uri() if uri == _local_uri() else None
        mlflow.create_experiment(EXPERIMENT, artifact_location=location)
    mlflow.set_experiment(EXPERIMENT)


def log_run(
    name: str,
    params: dict[str, Any] | None = None,
    metrics: dict[str, float] | None = None,
    tags: dict[str, str] | None = None,
    artifacts: list[str] | None = None,
) -> str | None:
    """Record one run. Returns the run id, or None when tracking is unavailable."""
    if os.environ.get("RECO_TRACKING", "1") == "0":
        return None
    try:
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow
    except ImportError:
        return None
    try:
        uri = tracking_uri()
        mlflow.set_tracking_uri(uri)
        _use_experiment(mlflow, uri)
        with mlflow.start_run(run_name=name) as run:
            if params:
                mlflow.log_params({_key(k): v for k, v in params.items()})
            if metrics:
                mlflow.log_metrics(
                    {_key(k): float(v) for k, v in metrics.items() if v is not None and v == v}  # drops NaN
                )
            if tags:
                mlflow.set_tags(tags)
            for path in artifacts or []:
                mlflow.log_artifact(path)
            return run.info.run_id
    except Exception as exc:  # tracking must never break a run
        print(f"tracking: run {name!r} was not recorded ({type(exc).__name__}: {str(exc)[:120]})", flush=True)
        return None


def sync_from_results(eval_dir: Any, dataset_version: str = "") -> list[str]:
    """Record a run for every model that has saved result files but no "final" run in the store.

    The result files under `artifacts/eval` are the source of truth; this only mirrors them, so a
    tracking store can be rebuilt (new machine, new server) without evaluating anything again.
    Returns the names that were recorded.
    """
    import json
    from pathlib import Path

    try:
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow
    except ImportError:
        return []
    root = Path(eval_dir)
    docs: dict[str, dict[str, dict[str, Any]]] = {}
    for split in ("val", "test"):
        for path in sorted((root / split).glob("*.json")):
            docs.setdefault(path.stem, {})[split] = json.loads(path.read_text())
    try:
        uri = tracking_uri()
        mlflow.set_tracking_uri(uri)
        _use_experiment(mlflow, uri)
        runs = mlflow.search_runs(experiment_names=[EXPERIMENT], filter_string="tags.stage = 'final'")
        have = set(runs["tags.mlflow.runName"]) if len(runs) else set()
    except Exception as exc:
        print(f"tracking: store not reachable ({type(exc).__name__}: {str(exc)[:120]})", flush=True)
        return []
    done: list[str] = []
    for name, by_split in docs.items():
        if name in have:
            continue
        ref = by_split.get("test") or by_split["val"]
        run_id = log_run(
            name,
            params=ref.get("params") or {},
            metrics={
                f"{split}_{k}": v["value"]
                for split, doc in by_split.items()
                for k, v in doc["metrics"].items()
            },
            tags={
                "family": str(ref.get("family", "")),
                "dataset_version": dataset_version,
                "stage": "final",
                "trained_on": str(ref.get("trained_on", "")),
                "source": "mirrored from saved result files",
            },
        )
        if run_id:
            done.append(name)
    return done
