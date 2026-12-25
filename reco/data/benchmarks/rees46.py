"""REES46 "eCommerce behavior data from multi category store" -> common event schema.

Source (checked 2026-12-25 against the dataset's Kaggle metadata, the file server and a streamed
prefix of the October 2019 file):

- Page: https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store
  (version 8; 14,675,375,250 bytes unpacked for October and November 2019; `archive.zip` 4.29 GB)
- Monthly files, no login: https://data.rees46.com/datasets/marketplace/<YYYY>-<Mon>.csv.gz for
  2019-Oct to 2020-Apr. Sizes by HTTP Content-Length: Oct 1,741,928,540; Nov 2,890,421,023;
  Dec 2,951,549,375; Jan 2,390,063,923; Feb 2,347,087,112; Mar 2,417,362,205; Apr 2,929,933,389.
- Licence field on Kaggle: "Data files (c) Original Authors". The dataset card says: "You can use
  this dataset for free. Just mention the source of it: link to this page and link to REES46
  Marketing Platform." No standard licence is named.
- Columns: event_time ("2019-10-01 00:00:00 UTC"), event_type, product_id, category_id,
  category_code, brand, price, user_id, user_session.
- Event types per the card: view, cart, remove_from_cart, purchase. (The card's column table says
  "Only one kind of event: purchase", which contradicts its own event list and the data.)

A month is several GB unpacked, so the full month is filtered in Colab
(`notebooks/03_rees46_month.ipynb`) and only the result comes to this machine. This module runs the
same conversion on any local CSV or CSV.GZ with these columns, which also covers the small sibling
dataset "eCommerce events history in electronics store"
(https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-electronics-store,
`events.csv`, 105,762,287 bytes, same columns, same terms).

Mapping to the common schema:

- `ts`: `event_time` parsed as UTC, in milliseconds
- `user_id`, `item_id` (= `product_id`), `category_id`, `category_code`, `brand`, `price`: as published
- `event`: `event_type` unchanged; rows with any other value are dropped and counted
- `session_id`: dense index of `user_session`; rows without a session are dropped and counted
- `transaction_id`: null (the source has no order ID; purchases in one session form one order)

Filter: users are sampled, never events. A user is kept when
`(user_id * 2654435761 mod 2^32) mod 100 < user_sample_pct`, and all of a kept user's events are
kept, so funnels and sessions stay intact and the sample is reproducible from the ID alone.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from reco.data import benchmarks as bench

NAME = "rees46"
PAGE_URL = "https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store"
ATTRIBUTION_URL = "https://rees46.com"
LICENCE = "Free to use with attribution (link to the Kaggle page and to REES46 Marketing Platform); no standard licence named"
MONTHS = ("2019-Oct", "2019-Nov", "2019-Dec", "2020-Jan", "2020-Feb", "2020-Mar", "2020-Apr")
COLUMNS = {
    "event_time": "VARCHAR",
    "event_type": "VARCHAR",
    "product_id": "BIGINT",
    "category_id": "BIGINT",
    "category_code": "VARCHAR",
    "brand": "VARCHAR",
    "price": "DOUBLE",
    "user_id": "BIGINT",
    "user_session": "VARCHAR",
}
ELECTRONICS_NAME = "rees46_electronics"
ELECTRONICS_PAGE = "https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-electronics-store"
ELECTRONICS_DOWNLOAD = (
    "https://www.kaggle.com/api/v1/datasets/download/mkechinov/ecommerce-events-history-in-electronics-store"
)


def month_url(month: str) -> str:
    if month not in MONTHS:
        raise ValueError(f"unknown month {month!r}; expected one of {MONTHS}")
    return f"https://data.rees46.com/datasets/marketplace/{month}.csv.gz"


def user_sample_sql(column: str, pct: int) -> str:
    """SQL predicate of the user sample (Knuth multiplicative hash of the ID, then modulo 100)."""
    return f"((({column})::HUGEINT * 2654435761) % 4294967296) % 100 < {int(pct)}"


def in_user_sample(user_id: int, pct: int) -> bool:
    """The same rule in Python, for tests and for checking a notebook's output."""
    return (user_id * 2654435761 % 4294967296) % 100 < pct


def build(
    csv_paths: Iterable[Path] | Path,
    out_dir: Path | None = None,
    user_sample_pct: int = 100,
    val_quantile: float = 0.80,
    test_quantile: float = 0.90,
    name: str = NAME,
    source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert REES46-format CSV (or CSV.GZ) files into `events.parquet` plus a manifest."""
    if not 1 <= user_sample_pct <= 100:
        raise ValueError("user_sample_pct must be between 1 and 100")
    paths = [Path(csv_paths)] if isinstance(csv_paths, str | Path) else [Path(p) for p in csv_paths]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing or not paths:
        raise FileNotFoundError(f"missing input file(s): {missing}")
    out_dir = Path(out_dir or bench.BENCH_DIR / name)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = ", ".join(f"'{p.as_posix()}'" for p in paths)
    columns = ", ".join(f"'{k}': '{v}'" for k, v in COLUMNS.items())
    reader = f"read_csv([{files}], header=true, columns={{{columns}}})"
    events = ", ".join(f"'{e}'" for e in bench.EVENTS)
    con = bench.connect()
    try:
        counts = con.execute(
            f"""
            SELECT count(*) AS raw_rows,
                   count(*) FILTER (WHERE user_id IS NULL OR product_id IS NULL OR event_time IS NULL) AS no_key,
                   count(*) FILTER (WHERE event_type IS NULL OR event_type NOT IN ({events})) AS unknown_event,
                   count(*) FILTER (WHERE user_session IS NULL OR user_session = '') AS no_session,
                   count(*) FILTER (WHERE {user_sample_sql("user_id", user_sample_pct)}) AS in_sample
            FROM {reader}
            """
        ).fetchone()
        con.execute(
            f"""
            CREATE TEMP TABLE staging AS
            SELECT epoch_ms(strptime(replace(event_time, ' UTC', ''), '%Y-%m-%d %H:%M:%S')) AS ts,
                   user_id, user_session AS session_key, product_id AS item_id, event_type AS event,
                   category_id, price::FLOAT AS price, nullif(brand, '') AS brand,
                   nullif(category_code, '') AS category_code, NULL::BIGINT AS transaction_id
            FROM {reader}
            WHERE user_id IS NOT NULL AND product_id IS NOT NULL AND event_time IS NOT NULL
              AND event_type IN ({events})
              AND user_session IS NOT NULL AND user_session <> ''
              AND {user_sample_sql("user_id", user_sample_pct)}
            """
        )
        result = bench.finalize(con, "staging", out_dir / "events.parquet", val_quantile, test_quantile)
        stats = bench.summarise(out_dir / "events.parquet", con)
    finally:
        con.close()
    manifest = {
        "name": name,
        "page": PAGE_URL if name == NAME else ELECTRONICS_PAGE,
        "licence": LICENCE,
        "attribution": [PAGE_URL if name == NAME else ELECTRONICS_PAGE, ATTRIBUTION_URL],
        "source": source or {},
        "raw_files": {p.name: {"bytes": p.stat().st_size} for p in paths},
        "rules": {
            "user_sample_pct": user_sample_pct,
            "user_sample_rule": "(user_id * 2654435761 mod 2^32) mod 100 < user_sample_pct",
            "dropped": "rows without user, product, time or session; rows with an unknown event type; exact duplicate rows",
            "split_quantiles": [val_quantile, test_quantile],
        },
        "steps": {
            "raw_rows": int(counts[0]),
            "rows_without_key": int(counts[1]),
            "rows_with_unknown_event": int(counts[2]),
            "rows_without_session": int(counts[3]),
            "rows_of_sampled_users": int(counts[4]),
            **{k: v for k, v in result.items() if k != "split"},
        },
        "split": result["split"],
        "stats": stats,
    }
    bench.write_manifest(out_dir, manifest)
    return manifest
