"""Benchmark event logs (PLAN.md section 6.3) in one common event schema.

The benchmarks give what the store data cannot: real view, cart and purchase events with sessions.
Their item IDs are anonymous, so models trained on them appear in the Lab leaderboard as benchmark
results and are never served in the store.

Common event schema (`data/benchmarks/<name>/events.parquet`, one row per event, sorted by
`ts, user_id, item_id`):

| Column           | Type    | Null | Meaning |
|------------------|---------|------|---------|
| `ts`             | Int64   | no   | Event time, milliseconds since the Unix epoch, UTC |
| `user_id`        | Int64   | no   | Visitor or user ID as published by the source |
| `session_id`     | Int64   | no   | Dense session index, local to the dataset. From the source when it has sessions; otherwise derived (a new session after 30 minutes of inactivity) |
| `item_id`        | Int64   | no   | Product ID as published |
| `event`          | String  | no   | One of `view`, `cart`, `remove_from_cart`, `purchase` |
| `category_id`    | Int64   | yes  | Category of the item at the time of the event, when the source has one |
| `price`          | Float32 | yes  | Price at the time of the event; null when the source hides prices |
| `brand`          | String  | yes  | Brand, when the source has one |
| `category_code`  | String  | yes  | Readable category path such as `electronics.smartphone`, when the source has one |
| `transaction_id` | Int64   | yes  | Order ID for purchases, when the source has one |
| `split`          | Int8    | no   | 0 train, 1 validation, 2 test: a global temporal split (one cut for all users) |

Every dataset directory also holds `manifest.json`: source, licence, raw file sizes and hashes, filter
rules, row counts before and after each step, and the split timestamps (PLAN.md section 6.5).

Raw downloads are never committed (`data/` is gitignored) and large ones are never kept: the
loaders convert to compact Parquet and the caller deletes the raw file.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandera.polars as pa
import polars as pl

from reco import config

BENCH_DIR = config.DATA / "benchmarks"
EVENTS = ("view", "cart", "remove_from_cart", "purchase")
DAY_MS = 86_400_000
SESSION_GAP_MS = 30 * 60 * 1000
EVENT_SCHEMA: dict[str, Any] = {
    "ts": pl.Int64,
    "user_id": pl.Int64,
    "session_id": pl.Int64,
    "item_id": pl.Int64,
    "event": pl.String,
    "category_id": pl.Int64,
    "price": pl.Float32,
    "brand": pl.String,
    "category_code": pl.String,
    "transaction_id": pl.Int64,
    "split": pl.Int8,
}
# columns a loader must provide to `finalize` (`session_key` becomes `session_id`, `split` is added)
STAGING_COLUMNS = (
    "ts",
    "user_id",
    "session_key",
    "item_id",
    "event",
    "category_id",
    "price",
    "brand",
    "category_code",
    "transaction_id",
)


def events_schema() -> pa.DataFrameSchema:
    """Pandera schema of the common event table."""
    return pa.DataFrameSchema(
        {
            "ts": pa.Column(pl.Int64, pa.Check.gt(0)),
            "user_id": pa.Column(pl.Int64),
            "session_id": pa.Column(pl.Int64, pa.Check.ge(0)),
            "item_id": pa.Column(pl.Int64),
            "event": pa.Column(pl.String, pa.Check.isin(list(EVENTS))),
            "category_id": pa.Column(pl.Int64, nullable=True),
            "price": pa.Column(pl.Float32, pa.Check.ge(0), nullable=True),
            "brand": pa.Column(pl.String, nullable=True),
            "category_code": pa.Column(pl.String, nullable=True),
            "transaction_id": pa.Column(pl.Int64, nullable=True),
            "split": pa.Column(pl.Int8, pa.Check.isin([0, 1, 2])),
        },
        strict=True,
        name="benchmark_events",
    )


def connect(memory: str = "2GB", threads: int = 4) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory}'")
    con.execute(f"SET threads={int(threads)}")
    tmp = config.INTERIM / "duckdb_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory='{tmp.as_posix()}'")
    return con


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _iso(ms: int | float | None) -> str | None:
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%d") if ms is not None else None


def finalize(
    con: duckdb.DuckDBPyConnection,
    staging: str,
    out_path: Path,
    val_quantile: float = 0.80,
    test_quantile: float = 0.90,
) -> dict[str, Any]:
    """Turn a staging relation into `events.parquet`: de-duplicate, index sessions, split by time.

    `staging` names a table or view with the columns in `STAGING_COLUMNS`. Exact duplicate rows are
    dropped. The cut-offs are the given quantiles of event time, floored to a UTC day boundary.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = ", ".join(STAGING_COLUMNS)
    n_in = con.execute(f"SELECT count(*) FROM {staging}").fetchone()[0]
    con.execute(f"CREATE OR REPLACE TEMP TABLE _events AS SELECT DISTINCT {cols} FROM {staging}")
    n = con.execute("SELECT count(*) FROM _events").fetchone()[0]
    if n == 0:
        raise ValueError("no events left after filtering")
    t_val, t_test = con.execute(
        f"SELECT quantile_cont(ts, {val_quantile}), quantile_cont(ts, {test_quantile}) FROM _events"
    ).fetchone()
    t_val, t_test = int(t_val // DAY_MS * DAY_MS), int(t_test // DAY_MS * DAY_MS)
    con.execute(
        f"""
        COPY (
            SELECT ts::BIGINT AS ts, user_id::BIGINT AS user_id,
                   (dense_rank() OVER (ORDER BY session_key) - 1)::BIGINT AS session_id,
                   item_id::BIGINT AS item_id, event::VARCHAR AS event, category_id::BIGINT AS category_id,
                   price::FLOAT AS price, brand::VARCHAR AS brand, category_code::VARCHAR AS category_code,
                   transaction_id::BIGINT AS transaction_id,
                   (CASE WHEN ts < {t_val} THEN 0 WHEN ts < {t_test} THEN 1 ELSE 2 END)::TINYINT AS split
            FROM _events
            ORDER BY ts, user_id, item_id
        ) TO '{out_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    con.execute("DROP TABLE _events")
    return {
        "rows_in": int(n_in),
        "exact_duplicates_dropped": int(n_in - n),
        "rows": int(n),
        "split": {"t_val_ms": t_val, "t_test_ms": t_test, "t_val": _iso(t_val), "t_test": _iso(t_test)},
    }


def summarise(path: Path, con: duckdb.DuckDBPyConnection | None = None) -> dict[str, Any]:
    """Aggregate counts of an `events.parquet`, for the manifest and the data card."""
    own = con is None
    con = con or connect()
    src = f"read_parquet('{Path(path).as_posix()}')"
    try:
        total = con.execute(
            f"""
            SELECT count(*), count(DISTINCT user_id), count(DISTINCT item_id), count(DISTINCT session_id),
                   min(ts), max(ts), count(category_id), count(price), count(brand), count(transaction_id),
                   count(DISTINCT category_id)
            FROM {src}
            """
        ).fetchone()
        by_event = dict(con.execute(f"SELECT event, count(*) FROM {src} GROUP BY 1").fetchall())
        by_split = con.execute(
            f"SELECT split, count(*), count(DISTINCT user_id), min(ts), max(ts) FROM {src} GROUP BY 1 ORDER BY 1"
        ).fetchall()
        funnel = con.execute(
            f"""
            SELECT count(*) AS sessions,
                   count(*) FILTER (WHERE has_cart) AS with_cart,
                   count(*) FILTER (WHERE has_purchase) AS with_purchase,
                   quantile_cont(n, 0.5) AS median_events, quantile_cont(n, 0.9) AS p90_events
            FROM (
                SELECT session_id, count(*) AS n, bool_or(event = 'cart') AS has_cart,
                       bool_or(event = 'purchase') AS has_purchase
                FROM {src} GROUP BY 1
            )
            """
        ).fetchone()
        per_user = con.execute(
            f"SELECT quantile_cont(n, 0.5), quantile_cont(n, 0.9), max(n) FROM (SELECT count(*) n FROM {src} GROUP BY user_id)"
        ).fetchone()
    finally:
        if own:
            con.close()
    n = int(total[0])
    return {
        "events": n,
        "users": int(total[1]),
        "items": int(total[2]),
        "sessions": int(total[3]),
        "categories": int(total[10]),
        "first": _iso(total[4]),
        "last": _iso(total[5]),
        "by_event": {e: int(by_event.get(e, 0)) for e in EVENTS},
        "share_with_category": total[6] / n if n else 0.0,
        "share_with_price": total[7] / n if n else 0.0,
        "share_with_brand": total[8] / n if n else 0.0,
        "share_with_transaction_id": total[9] / n if n else 0.0,
        "by_split": [
            {
                "split": ("train", "val", "test")[int(s)],
                "events": int(c),
                "users": int(u),
                "first": _iso(lo),
                "last": _iso(hi),
            }
            for s, c, u, lo, hi in by_split
        ],
        "sessions_with_cart": int(funnel[1]),
        "sessions_with_purchase": int(funnel[2]),
        "events_per_session": {"median": float(funnel[3]), "p90": float(funnel[4])},
        "events_per_user": {"median": float(per_user[0]), "p90": float(per_user[1]), "max": int(per_user[2])},
    }


def write_manifest(out_dir: Path, manifest: dict[str, Any]) -> Path:
    events = Path(out_dir) / "events.parquet"
    manifest = {
        **manifest,
        "events_file": {"bytes": events.stat().st_size, "sha256": sha256_file(events)},
        "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    path = Path(out_dir) / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def load_events(name: str, root: Path | None = None) -> pl.LazyFrame:
    """Lazy view of a prepared benchmark (`retailrocket`, `rees46`, `rees46_electronics`)."""
    path = Path(root or BENCH_DIR) / name / "events.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; see docs/data-cards/ for how to prepare `{name}`")
    return pl.scan_parquet(path)


def load_manifest(name: str, root: Path | None = None) -> dict[str, Any]:
    return json.loads((Path(root or BENCH_DIR) / name / "manifest.json").read_text(encoding="utf-8"))
