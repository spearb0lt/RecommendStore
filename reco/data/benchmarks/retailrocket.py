"""RetailRocket recommender system dataset -> common event schema.

Source (checked 2026-12-25 against the dataset's Kaggle metadata and the downloaded archive):

- Page: https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset (version 2)
- Licence: CC BY-NC-SA 4.0 (non-commercial, share-alike)
- Archive: `archive.zip`, 304,719,974 bytes, holding
    events.csv                 94,237,913 bytes   timestamp, visitorid, event, itemid, transactionid
    category_tree.csv              14,454 bytes   categoryid, parentid
    item_properties_part1.csv 484,315,749 bytes   timestamp, itemid, property, value
    item_properties_part2.csv 408,929,907 bytes   timestamp, itemid, property, value
- Published counts: 2,756,101 events (2,664,312 views, 69,332 add-to-carts, 22,457 transactions)
  from 1,407,580 visitors over 4.5 months. `manifest.json` records whether the file matches.

Download. `https://www.kaggle.com/api/v1/datasets/download/retailrocket/ecommerce-dataset` answered
with a redirect to the archive without any login on 2026-12-25, so `download()` needs no
credentials. If Kaggle changes that, download `archive.zip` by hand from the page above (needs a
Kaggle account), put it at `data/benchmarks/retailrocket/raw/archive.zip` and run `build()`.

Mapping to the common schema:

- `event`: view -> view, addtocart -> cart, transaction -> purchase
- `ts`: `timestamp` is already Unix milliseconds
- `category_id`: the item's `categoryid` property in force at the event time (the property file is a
  change log, so this is an as-of join); when an event precedes the item's first snapshot, the first
  known category is used
- `session_id`: the source has no sessions; a new session starts after 30 minutes of inactivity
- `price`, `brand`, `category_code`: null (all other item properties are hashed)
- `transaction_id`: `transactionid`

Only the `categoryid` rows of the two property files (0.9 GB unpacked) are read, straight from the
zip; the property files are never unpacked to disk.
"""

from __future__ import annotations

import csv
import io
import shutil
import zipfile
from pathlib import Path
from typing import Any

from reco.data import benchmarks as bench

NAME = "retailrocket"
PAGE_URL = "https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset"
DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/retailrocket/ecommerce-dataset"
LICENCE = "CC BY-NC-SA 4.0"
EVENT_MAP = {"view": "view", "addtocart": "cart", "transaction": "purchase"}
PUBLISHED = {
    "events": 2_756_101,
    "view": 2_664_312,
    "cart": 69_332,
    "purchase": 22_457,
    "users": 1_407_580,
}
PROPERTY_FILES = ("item_properties_part1.csv", "item_properties_part2.csv")


def download(dest: Path | None = None) -> Path:
    """Fetch `archive.zip` (about 305 MB). No credentials are sent."""
    from reco.data.download import fetch_file

    dest = Path(dest or bench.BENCH_DIR / NAME / "raw" / "archive.zip")
    return fetch_file(DOWNLOAD_URL, dest)


def extract(archive: Path, raw_dir: Path | None = None) -> Path:
    """Unpack what the loader needs from the archive into `raw_dir`.

    Writes `events.csv`, `category_tree.csv` and `item_category.csv` (the `categoryid` rows of the
    property files: timestamp, itemid, categoryid).
    """
    archive = Path(archive)
    raw_dir = Path(raw_dir or archive.parent)
    raw_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
        for member in ("events.csv", "category_tree.csv"):
            if member not in names:
                raise FileNotFoundError(f"{member} is not in {archive}")
            with zf.open(member) as src, (raw_dir / member).open("wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
        with (raw_dir / "item_category.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["timestamp", "itemid", "categoryid"])
            for member in PROPERTY_FILES:
                if member not in names:
                    continue
                with zf.open(member) as src:
                    reader = csv.reader(io.TextIOWrapper(src, encoding="utf-8", newline=""))
                    header = next(reader, None)
                    if header != ["timestamp", "itemid", "property", "value"]:
                        raise ValueError(f"unexpected header in {member}: {header}")
                    for row in reader:
                        if len(row) == 4 and row[2] == "categoryid":
                            writer.writerow([row[0], row[1], row[3]])
    return raw_dir


def build(
    raw_dir: Path | None = None,
    out_dir: Path | None = None,
    val_quantile: float = 0.80,
    test_quantile: float = 0.90,
    session_gap_ms: int = bench.SESSION_GAP_MS,
    source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert the extracted CSV files into `events.parquet`, `categories.parquet` and a manifest."""
    out_dir = Path(out_dir or bench.BENCH_DIR / NAME)
    raw_dir = Path(raw_dir or out_dir / "raw")
    events_csv, tree_csv, cat_csv = (
        raw_dir / "events.csv",
        raw_dir / "category_tree.csv",
        raw_dir / "item_category.csv",
    )
    if not events_csv.is_file():
        raise FileNotFoundError(f"{events_csv} is missing; run extract() on the archive first")
    out_dir.mkdir(parents=True, exist_ok=True)
    con = bench.connect()
    try:
        con.execute(
            f"""
            CREATE TEMP TABLE raw_events AS
            SELECT * FROM read_csv('{events_csv.as_posix()}', header=true, columns={{
                'timestamp': 'BIGINT', 'visitorid': 'BIGINT', 'event': 'VARCHAR', 'itemid': 'BIGINT',
                'transactionid': 'BIGINT'}})
            """
        )
        raw_rows = con.execute("SELECT count(*) FROM raw_events").fetchone()[0]
        raw_by_event = dict(con.execute("SELECT event, count(*) FROM raw_events GROUP BY 1").fetchall())
        raw_users = con.execute("SELECT count(DISTINCT visitorid) FROM raw_events").fetchone()[0]
        unknown = con.execute(
            "SELECT count(*) FROM raw_events WHERE event NOT IN ('view', 'addtocart', 'transaction')"
        ).fetchone()[0]
        if cat_csv.is_file():
            con.execute(
                f"""
                CREATE TEMP TABLE item_cat AS
                SELECT timestamp AS ts, itemid AS item_id, categoryid AS category_id
                FROM read_csv('{cat_csv.as_posix()}', header=true, columns={{
                    'timestamp': 'BIGINT', 'itemid': 'BIGINT', 'categoryid': 'BIGINT'}})
                """
            )
        else:
            con.execute("CREATE TEMP TABLE item_cat (ts BIGINT, item_id BIGINT, category_id BIGINT)")
        con.execute(
            "CREATE TEMP TABLE first_cat AS SELECT item_id, arg_min(category_id, ts) AS category_id FROM item_cat GROUP BY 1"
        )
        mapping = " ".join(f"WHEN '{k}' THEN '{v}'" for k, v in EVENT_MAP.items())
        con.execute(
            f"""
            CREATE TEMP TABLE staging AS
            WITH e AS (
                SELECT timestamp AS ts, visitorid AS user_id, itemid AS item_id,
                       CASE event {mapping} END AS event, transactionid AS transaction_id
                FROM raw_events
                WHERE event IN ('view', 'addtocart', 'transaction')
                  AND timestamp IS NOT NULL AND visitorid IS NOT NULL AND itemid IS NOT NULL
            ),
            gaps AS (
                SELECT *, (ts - lag(ts) OVER (PARTITION BY user_id ORDER BY ts) > {int(session_gap_ms)})::INT AS brk
                FROM e
            ),
            sess AS (
                SELECT * EXCLUDE (brk),
                       sum(coalesce(brk, 0)) OVER (
                           PARTITION BY user_id ORDER BY ts ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                       ) AS seq
                FROM gaps
            )
            SELECT s.ts, s.user_id, (s.user_id::HUGEINT * 1000000 + s.seq) AS session_key, s.item_id, s.event,
                   coalesce(c.category_id, f.category_id) AS category_id,
                   NULL::FLOAT AS price, NULL::VARCHAR AS brand, NULL::VARCHAR AS category_code, s.transaction_id
            FROM sess s
            ASOF LEFT JOIN item_cat c ON s.item_id = c.item_id AND s.ts >= c.ts
            LEFT JOIN first_cat f ON s.item_id = f.item_id
            """
        )
        result = bench.finalize(con, "staging", out_dir / "events.parquet", val_quantile, test_quantile)
        n_categories = 0
        if tree_csv.is_file():
            con.execute(
                f"""
                COPY (
                    SELECT categoryid AS category_id, parentid AS parent_id
                    FROM read_csv('{tree_csv.as_posix()}', header=true,
                                  columns={{'categoryid': 'BIGINT', 'parentid': 'BIGINT'}})
                    ORDER BY 1
                ) TO '{(out_dir / "categories.parquet").as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
            n_categories = con.execute(
                f"SELECT count(*) FROM read_parquet('{(out_dir / 'categories.parquet').as_posix()}')"
            ).fetchone()[0]
        stats = bench.summarise(out_dir / "events.parquet", con)
    finally:
        con.close()
    got = {
        "events": int(raw_rows),
        **{v: int(raw_by_event.get(k, 0)) for k, v in EVENT_MAP.items()},
        "users": int(raw_users),
    }
    manifest = {
        "name": NAME,
        "page": PAGE_URL,
        "download": DOWNLOAD_URL,
        "licence": LICENCE,
        "source": source or {},
        "raw_files": {
            p.name: {"bytes": p.stat().st_size, "sha256": bench.sha256_file(p)}
            for p in (events_csv, tree_csv, cat_csv)
            if p.is_file()
        },
        "rules": {
            "event_map": EVENT_MAP,
            "session_gap_minutes": session_gap_ms / 60000,
            "category": "categoryid property as of the event time; first known category otherwise",
            "split_quantiles": [val_quantile, test_quantile],
        },
        "steps": {
            "raw_rows": int(raw_rows),
            "rows_with_unknown_event": int(unknown),
            **{k: v for k, v in result.items() if k != "split"},
        },
        "split": result["split"],
        "category_tree_rows": int(n_categories),
        "published_counts": PUBLISHED,
        "raw_counts": got,
        "raw_counts_match_published": got == PUBLISHED,
        "stats": stats,
    }
    bench.write_manifest(out_dir, manifest)
    return manifest


def prepare(archive: Path | None = None, keep_raw: bool = False) -> dict[str, Any]:
    """Download (if needed), extract, build, and delete the raw files unless `keep_raw`."""
    out_dir = bench.BENCH_DIR / NAME
    archive = Path(archive or out_dir / "raw" / "archive.zip")
    if not archive.is_file():
        download(archive)
    source = {"archive_bytes": archive.stat().st_size, "archive_sha256": bench.sha256_file(archive)}
    raw_dir = extract(archive)
    manifest = build(raw_dir, out_dir, source=source)
    if not keep_raw:
        shutil.rmtree(raw_dir, ignore_errors=True)
    return manifest
