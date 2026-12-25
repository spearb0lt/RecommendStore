"""The Lab's "Event pipeline" page: what is in the stream, the lake, the dbt models and the feature
store right now. Written by `reco stream report` to artifacts/lab/pipeline.json.

Every number is read from the thing itself when the report is built (broker offsets, Parquet files,
the DuckDB warehouse, the feature files). A part that is not there is reported as not there; the
page never shows a number from an earlier run.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from reco.stream import events as E
from reco.stream.lake import LAKE, LakeWriter
from reco.stream.models import WAREHOUSE

MARTS = (
    ("stg_impressions", "One row per shown position, de-duplicated by event id."),
    ("stg_outcomes", "One row per click, add to cart, purchase and so on, de-duplicated."),
    (
        "fct_policy_surface_daily",
        "Slates, clicks, purchases, revenue and latency per day, surface and policy.",
    ),
    ("fct_item_daily", "Exposures and actions per item and day."),
    ("fct_position_ctr", "Click-through rate by position on each surface."),
    ("fct_propensity_daily", "The logged propensities per day and policy: range and validity."),
    ("fct_item_features_daily", "Seven-day activity per item, one row per day (feature table)."),
    ("fct_visitor_features_daily", "Seven-day activity per visitor, one row per day (feature table)."),
)


def _stream(bootstrap: str) -> dict[str, Any]:
    try:
        from reco.stream.worker import broker_reachable, group_lag
    except ImportError:
        return {"state": "the mlops dependency group is not installed", "topics": {}}
    try:
        if not broker_reachable(bootstrap):
            return {"state": "no broker is reachable", "topics": {}}
        return {"state": "reachable", "topics": group_lag(bootstrap)}
    except Exception as exc:
        return {"state": f"could not be read ({type(exc).__name__})", "topics": {}}


def _warehouse(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {
            "state": "not built",
            "tables": {},
            "policy_rows": [],
            "position_rows": [],
            "propensity": None,
        }
    import duckdb

    con = duckdb.connect(str(path), read_only=True)
    try:
        present = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
        tables = {
            name: int(con.execute(f"SELECT count(*) FROM {name}").fetchall()[0][0])
            for name, _ in MARTS
            if name in present
        }
        policy_rows: list[dict[str, Any]] = []
        if "fct_policy_surface_daily" in present:
            cur = con.execute(
                """
                SELECT surface, policy_id, bool_or(is_simulated) AS simulated,
                       bool_and(is_simulated) AS only_simulated, sum(slates) AS slates,
                       sum(items_shown) AS items_shown, sum(clicks) AS clicks, sum(purchases) AS purchases,
                       sum(slates_clicked) / sum(slates) AS slate_ctr,
                       sum(latency_ms_mean * slates) / sum(slates) AS latency_ms_mean,
                       max(latency_ms_p95) AS latency_ms_p95_worst_day
                FROM fct_policy_surface_daily GROUP BY surface, policy_id ORDER BY slates DESC LIMIT 40
                """
            )
            names = [d[0] for d in cur.description]
            policy_rows = [dict(zip(names, row, strict=True)) for row in cur.fetchall()]
        position_rows: list[dict[str, Any]] = []
        if "fct_position_ctr" in present:
            cur = con.execute(
                """
                SELECT position, sum(exposures) AS exposures, sum(clicks) AS clicks,
                       sum(clicks) / sum(exposures) AS ctr
                FROM fct_position_ctr WHERE position < 12 GROUP BY position ORDER BY position
                """
            )
            names = [d[0] for d in cur.description]
            position_rows = [dict(zip(names, row, strict=True)) for row in cur.fetchall()]
        propensity = None
        if "fct_propensity_daily" in present:
            row = con.execute(
                """
                SELECT sum(positions), sum(sampled_positions), min(propensity_min), sum(invalid_propensities)
                FROM fct_propensity_daily
                """
            ).fetchall()[0]
            if row[0]:
                propensity = {
                    "positions": int(row[0]),
                    "sampled": int(row[1] or 0),
                    "smallest": None if row[2] is None else float(row[2]),
                    "invalid": int(row[3] or 0),
                }
    finally:
        con.close()
    return {
        "state": "built",
        "built_at": datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(timespec="seconds"),
        "tables": tables,
        "policy_rows": policy_rows,
        "position_rows": position_rows,
        "propensity": propensity,
    }


def _dbt_run(warehouse: Path) -> dict[str, Any] | None:
    """What the last `dbt build` reported, from its run_results.json."""
    path = warehouse.parent / "dbt" / "target" / "run_results.json"
    if not path.is_file():
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    by: dict[str, dict[str, int]] = {}
    for r in doc.get("results", []):
        kind = str(r.get("unique_id", "")).split(".")[0]
        by.setdefault(kind, {}).setdefault(str(r.get("status")), 0)
        by[kind][str(r.get("status"))] += 1
    return {"generated_at": doc.get("metadata", {}).get("generated_at"), "by_kind": by}


def _features(feast_dir: Path) -> dict[str, Any]:
    import duckdb

    from reco.features.store import TABLES, TTL

    out: dict[str, Any] = {
        "ttl_days": TTL.days,
        "views": {},
        "registry": (feast_dir / "registry.db").is_file(),
    }
    out["online_sqlite"] = (feast_dir / "online.db").is_file()
    con = duckdb.connect()
    try:
        for view, (_table, key, features) in TABLES.items():
            path = feast_dir / "data" / f"{view}.parquet"
            if not path.is_file():
                out["views"][view] = None
                continue
            target = path.as_posix().replace("'", "''")
            rows, keys, first, last = con.execute(
                f"SELECT count(*), count(DISTINCT {key}), min(feature_ts), max(feature_ts) FROM read_parquet('{target}')"
            ).fetchall()[0]
            out["views"][view] = {
                "key": key,
                "features": list(features),
                "rows": int(rows),
                "keys": int(keys),
                "first": None if first is None else str(first),
                "last": None if last is None else str(last),
            }
    finally:
        con.close()
    return out


def collect(
    bootstrap: str = "127.0.0.1:9092",
    lake_root: Path | None = None,
    warehouse: Path | None = None,
    feast_dir: Path | None = None,
) -> dict[str, Any]:
    from reco.features.store import FEAST_DIR

    warehouse = Path(warehouse or WAREHOUSE)
    return {
        "stream": _stream(bootstrap),
        "lake": LakeWriter(Path(lake_root) if lake_root else None).summary(),
        "lake_root": str(Path(lake_root or LAKE)),
        "warehouse": _warehouse(warehouse),
        "dbt": _dbt_run(warehouse),
        "features": _features(Path(feast_dir or FEAST_DIR)),
    }


def lab_document(found: dict[str, Any]) -> dict[str, Any]:
    from reco.ops.labdoc import col, document

    stream, lake, wh, feats = found["stream"], found["lake"], found["warehouse"], found["features"]
    lake_rows = sum(int(s["rows"]) for s in lake.values())
    stream_rows = [
        {"topic": topic, **stats, "state": "caught up" if stats["lag"] == 0 else f"{stats['lag']:,} behind"}
        for topic, stats in stream["topics"].items()
    ]
    lake_table = [
        {
            "table": table,
            "rows": s["rows"],
            "events": s.get("events", 0),
            "files": s["files"],
            "mb": round(s["bytes"] / 1e6, 2),
            "days": "none" if s["first_day"] is None else f"{s['first_day']} to {s['last_day']}",
        }
        for table, s in lake.items()
    ]
    stream_blocks: list[dict[str, Any]] = [
        {
            "type": "kv",
            "rows": [
                ["Broker", stream["state"]],
                ["Topics", ", ".join(E.TOPICS.values())],
                ["Message key", "the visitor id, so one visitor's events stay in order"],
                [
                    "Delivery",
                    "after the database commit, from the stored row; the lake de-duplicates by event id",
                ],
            ],
        }
    ]
    if stream_rows:
        stream_blocks.append(
            {
                "type": "table",
                "columns": [
                    col("topic", "Topic"),
                    col("partitions", "Partitions", "integer"),
                    col("messages", "Messages on the broker", "integer"),
                    col("lag", "Not yet in the lake", "integer"),
                    col("state", "Lake writer"),
                ],
                "rows": stream_rows,
            }
        )
    sections: list[dict[str, Any]] = [
        {
            "id": "stream",
            "title": "From the API to the stream",
            "text": "The database is the system of record. When a decision or an action has been committed, the "
            "API hands a copy to a Kafka producer; a rolled-back request sends nothing. The stream exists in "
            "the local MLOps profile only: the live demo writes to its database and nowhere else.",
            "blocks": stream_blocks,
        },
        {
            "id": "lake",
            "title": "The lake",
            "text": "A worker reads both topics and writes Parquet files partitioned by day, then commits its "
            "offsets. A file's name carries the partition and offset range it holds, and a batch that is "
            "written again replaces its files, so a crash between writing and committing leaves no duplicates.",
            "blocks": [
                {
                    "type": "table",
                    "columns": [
                        col("table", "Table"),
                        col("rows", "Rows", "integer"),
                        col("events", "Distinct events", "integer"),
                        col("files", "Files", "integer"),
                        col("mb", "MB", "number"),
                        col("days", "Days"),
                    ],
                    "rows": lake_table,
                }
            ],
        },
    ]

    model_blocks: list[dict[str, Any]] = []
    if wh["state"] != "built":
        model_blocks.append(
            {
                "type": "note",
                "tone": "neutral",
                "text": "The warehouse has not been built. Run `reco stream models`.",
            }
        )
    else:
        notes = dict(MARTS)
        model_blocks.append(
            {
                "type": "table",
                "columns": [
                    col("model", "Model"),
                    col("rows", "Rows", "integer"),
                    col("what", "What it holds"),
                ],
                "rows": [
                    {"model": name, "rows": rows, "what": notes.get(name, "")}
                    for name, rows in wh["tables"].items()
                ],
            }
        )
        dbt = found.get("dbt")
        if dbt:
            parts = [
                f"{kind}s: " + ", ".join(f"{n} {status}" for status, n in sorted(counts.items()))
                for kind, counts in sorted(dbt["by_kind"].items())
            ]
            failed = any(s not in ("success", "pass") for counts in dbt["by_kind"].values() for s in counts)
            model_blocks.append(
                {
                    "type": "note",
                    "tone": "warning" if failed else "success",
                    "text": f"Last dbt build ({dbt['generated_at']}): " + "; ".join(parts) + ".",
                }
            )
    sections.append(
        {
            "id": "models",
            "title": "dbt models over the lake",
            "text": "Staging models read the Parquet files and drop repeated events. The marts are the tables "
            "an analyst or a monitor would query. The tests run with every build: a slate's positions are "
            "all there, a sampled position has a propensity in (0, 1], clicks never exceed exposures, and "
            "a feature table has one row per key and day.",
            "blocks": model_blocks,
        }
    )

    if wh["state"] == "built" and wh["policy_rows"]:
        simulated = any(r["simulated"] for r in wh["policy_rows"])
        blocks: list[dict[str, Any]] = [
            {
                "type": "table",
                "columns": [
                    col("surface", "Surface"),
                    col("policy_id", "Policy"),
                    col("slates", "Slates", "integer"),
                    col("items_shown", "Items shown", "integer"),
                    col("clicks", "Clicks", "integer"),
                    col("purchases", "Purchases", "integer"),
                    col("slate_ctr", "Slates with a click", "percent"),
                    col("latency_ms_mean", "Mean engine ms", "number"),
                ],
                "rows": wh["policy_rows"],
            }
        ]
        if wh["position_rows"]:
            blocks.append(
                {
                    "type": "table",
                    "columns": [
                        col("position", "Position (0 = first)", "integer"),
                        col("exposures", "Exposures", "integer"),
                        col("clicks", "Clicks", "integer"),
                        col("ctr", "Click-through rate", "percent"),
                    ],
                    "rows": wh["position_rows"],
                }
            )
        if wh["propensity"]:
            p = wh["propensity"]
            blocks.append(
                {
                    "type": "kv",
                    "rows": [
                        ["Positions logged", f"{p['positions']:,}"],
                        ["With a propensity", f"{p['sampled']:,}"],
                        ["Smallest propensity", "none" if p["smallest"] is None else f"{p['smallest']:.6f}"],
                        ["Invalid propensities", f"{p['invalid']:,}"],
                    ],
                }
            )
        blocks.append(
            {
                "type": "note",
                "tone": "warning",
                "text": "These rows are whatever traffic reached this machine's API: load tests, the simulator and "
                "browsing by hand. They show that the pipeline carries the events through; they say nothing "
                "about real shoppers."
                + (
                    " Rows from simulated visitors are included and are flagged as simulated in the lake."
                    if simulated
                    else ""
                ),
            }
        )
        sections.append(
            {
                "id": "marts",
                "title": "What the marts hold",
                "text": "Bots and internal requests are left out, as in the monitors.",
                "blocks": blocks,
            }
        )

    views = []
    for view, v in feats["views"].items():
        views.append(
            {
                "view": view,
                "key": "not exported" if v is None else v["key"],
                "features": "" if v is None else ", ".join(v["features"]),
                "rows": 0 if v is None else v["rows"],
                "keys": 0 if v is None else v["keys"],
                "until": "" if v is None or v["last"] is None else v["last"],
            }
        )
    sections.append(
        {
            "id": "features",
            "title": "Feature store",
            "text": "Two Feast feature views over the dbt feature tables. Each row is stamped with the end of the "
            "day it summarises, the first instant it could have been known, and Feast joins on that stamp: "
            f"a training example never sees activity from its own day. A value older than {feats['ttl_days']} days "
            "reads as missing. The recommenders in this project score from a history and do not read these "
            "features; the store is here to show the point-in-time join done correctly.",
            "blocks": [
                {
                    "type": "table",
                    "columns": [
                        col("view", "Feature view"),
                        col("key", "Key"),
                        col("features", "Features"),
                        col("rows", "Rows", "integer"),
                        col("keys", "Keys", "integer"),
                        col("until", "Newest row"),
                    ],
                    "rows": views,
                },
                {
                    "type": "kv",
                    "rows": [
                        [
                            "Definitions registered",
                            "yes" if feats["registry"] else "no (`reco features apply`)",
                        ],
                        ["Online store (SQLite) loaded", "yes" if feats["online_sqlite"] else "no"],
                    ],
                },
            ],
        }
    )
    rows = wh.get("policy_rows") or []
    any_simulated = any(r.get("simulated") for r in rows)
    all_simulated = bool(rows) and all(r.get("only_simulated") for r in rows)
    summary = (
        f"{lake_rows:,} rows in the lake; warehouse {wh['state']}"
        + (f" with {len(wh['tables'])} models" if wh["state"] == "built" else "")
        + f"; broker {stream['state']}."
    )
    data = {
        "title": "Event pipeline",
        "summary": summary,
        "badges": [
            {"label": "local MLOps profile", "tone": "neutral"},
            *(
                [
                    {
                        "label": "All simulated data" if all_simulated else "Includes simulated data",
                        "tone": "warning",
                    }
                ]
                if any_simulated
                else []
            ),
        ],
        "sections": sections,
    }
    return document("pipeline", data)
