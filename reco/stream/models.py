"""Run the dbt models over the event lake (pipelines/dbt) into one local DuckDB file.

dbt is called in-process with absolute paths, so the command works from any directory and with a
profile path that contains a space. Needs the `mlops` dependency group.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from reco import config
from reco.stream.lake import LAKE

PROJECT = config.ROOT / "pipelines" / "dbt"
WAREHOUSE = config.ARTIFACTS / "lake" / "warehouse.duckdb"


def run_models(
    lake_root: Path | None = None,
    warehouse: Path | None = None,
    command: str = "build",
    select: str | None = None,
    quiet: bool = True,
) -> dict[str, Any]:
    """`dbt build` (models and their tests). Returns {success, nodes: [{name, type, status, seconds, message}]}."""
    from dbt.cli.main import dbtRunner

    lake_root = Path(lake_root or LAKE).resolve()
    warehouse = Path(warehouse or WAREHOUSE).resolve()
    warehouse.parent.mkdir(parents=True, exist_ok=True)
    work = warehouse.parent / "dbt"
    args = [
        command,
        "--project-dir", str(PROJECT),
        "--profiles-dir", str(PROJECT),
        "--target-path", str(work / "target"),
        "--log-path", str(work / "logs"),
        "--vars", json.dumps({"lake_root": lake_root.as_posix()}),
    ]  # fmt: skip
    if select:
        args += ["--select", select]
    if quiet:
        args = ["--quiet", *args]
    previous = os.environ.get("RECO_DBT_DUCKDB")
    os.environ["RECO_DBT_DUCKDB"] = warehouse.as_posix()
    try:
        result = dbtRunner().invoke(args)
    finally:
        _release_warehouse()
        if previous is None:
            os.environ.pop("RECO_DBT_DUCKDB", None)
        else:
            os.environ["RECO_DBT_DUCKDB"] = previous
    nodes = [
        {
            "name": r.node.name,
            "type": str(r.node.resource_type),
            "status": str(r.status),
            "seconds": round(float(r.execution_time or 0.0), 3),
            "message": r.message,
        }
        for r in getattr(result.result, "results", None) or []
    ]
    return {
        "success": bool(result.success),
        "error": None
        if result.exception is None
        else f"{type(result.exception).__name__}: {result.exception}",
        "warehouse": str(warehouse),
        "lake_root": str(lake_root),
        "nodes": nodes,
    }


def _release_warehouse() -> None:
    """The dbt DuckDB adapter keeps one database handle per process. Close it, so that whoever
    called (a test, the feature pipeline, a notebook) can open the file it has just built."""
    try:
        from dbt.adapters.duckdb.connections import DuckDBConnectionManager

        DuckDBConnectionManager.close_all_connections()
    except Exception:  # an adapter version without this hook: the handle is closed at exit anyway
        pass
