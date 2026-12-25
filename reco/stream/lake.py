"""The Parquet lake: the stream's events as flat, typed, day-partitioned files.

    <root>/impressions/dt=2026-12-25/part-p000-000000000120-000000000619.parquet
    <root>/outcomes/dt=2026-12-25/part-p002-000000000040-000000000311.parquet

`impressions` has one row per shown item (a slate of twelve is twelve rows), which is the shape
every analysis wants: exposure counts, click-through by position, propensity checks. `outcomes`
has one row per action.

Exactly-once in effect. A file is named after the Kafka partition and the offset range it holds,
and the worker commits its offsets only after the files of a batch are on disk. If it dies in
between, the batch is read again from the last committed offset; `write_batch` first removes every
file of that partition that starts at or after the batch's first offset (they can only be the
uncommitted leftovers) and then writes the batch again. Files appear under their final name by an
atomic rename, so a reader never sees half a file.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from reco import config

LAKE = config.DATA / "lake"

IMPRESSION_SCHEMA = pa.schema(
    [
        ("event_id", pa.string()),
        ("ts_ms", pa.int64()),
        ("request_id", pa.string()),
        ("visitor_id", pa.string()),
        ("surface", pa.string()),
        ("page_type", pa.string()),
        ("policy_id", pa.string()),
        ("policy_version", pa.string()),
        ("experiment_id", pa.string()),
        ("variant", pa.string()),
        ("is_bot", pa.bool_()),
        ("is_internal", pa.bool_()),
        ("is_simulated", pa.bool_()),
        ("fallback_used", pa.bool_()),
        ("latency_ms", pa.float64()),
        ("slate_size", pa.int32()),
        ("item", pa.int32()),
        ("position", pa.int32()),
        ("score", pa.float64()),
        ("propensity", pa.float64()),
        ("sampled", pa.bool_()),
        ("price", pa.float64()),
        ("kafka_partition", pa.int32()),
        ("kafka_offset", pa.int64()),
    ]
)

OUTCOME_SCHEMA = pa.schema(
    [
        ("event_id", pa.string()),
        ("ts_ms", pa.int64()),
        ("visitor_id", pa.string()),
        ("request_id", pa.string()),
        ("position", pa.int32()),
        ("event_type", pa.string()),
        ("item", pa.int32()),
        ("dwell_ms", pa.int64()),
        ("quantity", pa.int32()),
        ("revenue_cents", pa.int64()),
        ("is_bot", pa.bool_()),
        ("is_internal", pa.bool_()),
        ("is_simulated", pa.bool_()),
        ("kafka_partition", pa.int32()),
        ("kafka_offset", pa.int64()),
    ]
)

TABLES = {"impression": "impressions", "outcome": "outcomes"}
SCHEMAS = {"impression": IMPRESSION_SCHEMA, "outcome": OUTCOME_SCHEMA}
_PART = re.compile(r"^part-p(\d{3})-(\d{12})-(\d{12})\.parquet$")


def _text(value: Any) -> str | None:
    return None if value is None else str(value)


def _number(value: Any, kind: type) -> Any:
    if value is None or isinstance(value, bool):
        return None
    try:
        return kind(value)
    except (TypeError, ValueError):
        return None


def flatten_impression(event: dict[str, Any], partition: int, offset: int) -> list[dict[str, Any]]:
    """One row per slate position. A message without a usable slate gives no rows."""
    p = event["payload"]
    slate = p.get("slate")
    if not isinstance(slate, list):
        return []
    base = {
        "event_id": event["event_id"],
        "ts_ms": event["ts_ms"],
        "request_id": _text(p.get("request_id")),
        "visitor_id": _text(p.get("visitor_id")),
        "surface": _text(p.get("surface")),
        "page_type": _text(p.get("page_type")),
        "policy_id": _text(p.get("policy_id")),
        "policy_version": _text(p.get("policy_version")),
        "experiment_id": _text(p.get("experiment_id")),
        "variant": _text(p.get("variant")),
        "is_bot": bool(p.get("is_bot", False)),
        "is_internal": bool(p.get("is_internal", False)),
        "is_simulated": bool(p.get("is_simulated", False)),
        "fallback_used": bool(p.get("fallback_used", False)),
        "latency_ms": _number(p.get("latency_ms"), float),
        "slate_size": len(slate),
        "kafka_partition": partition,
        "kafka_offset": offset,
    }
    rows = []
    for entry in slate:
        if not isinstance(entry, dict) or _number(entry.get("item"), int) is None:
            continue
        rows.append(
            {
                **base,
                "item": _number(entry.get("item"), int),
                "position": _number(entry.get("position"), int),
                "score": _number(entry.get("score"), float),
                "propensity": _number(entry.get("propensity"), float),
                "sampled": bool(entry.get("sampled", False)),
                "price": _number(entry.get("price"), float),
            }
        )
    return rows


def flatten_outcome(event: dict[str, Any], partition: int, offset: int) -> list[dict[str, Any]]:
    p = event["payload"]
    item = _number(p.get("item_id"), int)
    if item is None or not p.get("event_type"):
        return []
    return [
        {
            "event_id": event["event_id"],
            "ts_ms": event["ts_ms"],
            "visitor_id": _text(p.get("visitor_id")),
            "request_id": _text(p.get("request_id")),
            "position": _number(p.get("position"), int),
            "event_type": str(p["event_type"]),
            "item": item,
            "dwell_ms": _number(p.get("dwell_ms"), int),
            "quantity": _number(p.get("quantity"), int),
            "revenue_cents": _number(p.get("revenue_cents"), int),
            "is_bot": bool(p.get("is_bot", False)),
            "is_internal": bool(p.get("is_internal", False)),
            "is_simulated": bool(p.get("is_simulated", False)),
            "kafka_partition": partition,
            "kafka_offset": offset,
        }
    ]


FLATTEN = {"impression": flatten_impression, "outcome": flatten_outcome}


def day_of(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).strftime("%Y-%m-%d")


@dataclass(frozen=True)
class LakeFile:
    path: Path
    kind: str
    day: str
    partition: int
    first_offset: int
    last_offset: int
    rows: int


class LakeWriter:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root or LAKE)

    def table_dir(self, kind: str) -> Path:
        return self.root / TABLES[kind]

    def files(self, kind: str) -> list[LakeFile]:
        """Every data file of one table, from the names alone (no file is opened)."""
        out: list[LakeFile] = []
        base = self.table_dir(kind)
        if not base.is_dir():
            return out
        for day_dir in sorted(base.glob("dt=*")):
            for f in sorted(day_dir.glob("part-*.parquet")):
                m = _PART.match(f.name)
                if m:
                    out.append(LakeFile(f, kind, day_dir.name[3:], int(m[1]), int(m[2]), int(m[3]), rows=-1))
        return out

    def _remove_from(self, kind: str, partition: int, first_offset: int) -> int:
        removed = 0
        for f in self.files(kind):
            if f.partition == partition and f.first_offset >= first_offset:
                f.path.unlink(missing_ok=True)
                removed += 1
        return removed

    def write_batch(
        self, kind: str, partition: int, first_offset: int, last_offset: int, rows: Iterable[dict[str, Any]]
    ) -> list[LakeFile]:
        """Write the rows of one consumed offset range of one Kafka partition, one file per day.

        Safe to call again for the same or a longer range that starts at the same offset: earlier
        files from that offset on are replaced. An empty batch still clears the leftovers.
        """
        if last_offset < first_offset:
            raise ValueError("last_offset is before first_offset")
        self._remove_from(kind, partition, first_offset)
        by_day: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            by_day.setdefault(day_of(row["ts_ms"]), []).append(row)
        written: list[LakeFile] = []
        for day, day_rows in sorted(by_day.items()):
            folder = self.table_dir(kind) / f"dt={day}"
            folder.mkdir(parents=True, exist_ok=True)
            name = f"part-p{partition:03d}-{first_offset:012d}-{last_offset:012d}.parquet"
            tmp = folder / f".{name}.tmp"
            table = pa.Table.from_pylist(day_rows, schema=SCHEMAS[kind])
            pq.write_table(table, tmp, compression="zstd")
            os.replace(tmp, folder / name)
            written.append(
                LakeFile(folder / name, kind, day, partition, first_offset, last_offset, len(day_rows))
            )
        return written

    def glob(self, kind: str) -> str:
        """The pattern DuckDB reads the table with (`read_parquet(..., hive_partitioning = true)`)."""
        return (self.table_dir(kind) / "dt=*" / "*.parquet").as_posix()

    def summary(self) -> dict[str, Any]:
        """Rows, files, bytes and the day range per table, counted by DuckDB."""
        import duckdb

        out: dict[str, Any] = {}
        con = duckdb.connect()
        try:
            for kind, table in TABLES.items():
                files = self.files(kind)
                if not files:
                    out[table] = {"files": 0, "rows": 0, "bytes": 0, "first_day": None, "last_day": None}
                    continue
                pattern = self.glob(kind).replace("'", "''")
                rows, events = con.execute(
                    f"SELECT count(*), count(DISTINCT event_id) FROM read_parquet('{pattern}', hive_partitioning = true)"
                ).fetchone()
                out[table] = {
                    "files": len(files),
                    "rows": int(rows),
                    "events": int(events),
                    "bytes": sum(f.path.stat().st_size for f in files),
                    "first_day": min(f.day for f in files),
                    "last_day": max(f.day for f in files),
                }
        finally:
            con.close()
        return out
