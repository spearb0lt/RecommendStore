"""Data-quality audit of the processed dataset.

`audit()` measures the processed Parquet files and returns one dictionary of aggregate numbers:
nulls, duplicates, price outliers, timestamp anomalies, category depth, image availability (in the
data, plus a live HEAD check of a random sample of image URLs), interactions per user and per item,
department sizes, split sizes, cold items and users, cross-department users, baskets, the
sequential-structure test and the 2018 overlap.

`write()` renders that dictionary twice: `docs/data-card.md` (committed; aggregate numbers only) and
the Lab document `artifacts/lab/data_card.json` (format in `docs/lab-documents.md`).

All queries run in DuckDB directly on the Parquet files with a 2 GB memory limit, so the audit
never holds a whole table in Python. Nothing row-level leaves this module.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import httpx
import numpy as np

from reco import config

DAY_MS = 86_400_000
LAB_KIND = "data_card"
RELEASE_END_MS = 1_696_118_400_000  # 2023-10-01 UTC: the 2023 release ends in September 2023
RELEASE_START_MS = 831_000_000_000  # May 1996
SPLIT_NAMES = ("train", "val", "test")
_UA = {"User-Agent": "recommendstore-data-pipeline/0.1"}


def _iso(ms: int | float | None) -> str | None:
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%d") if ms is not None else None


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def gini(counts: np.ndarray) -> float:
    """Gini coefficient of a non-negative count vector (0 = equal, 1 = one item has everything)."""
    x = np.sort(np.asarray(counts, dtype=np.float64))
    n, total = len(x), x.sum()
    if n == 0 or total == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * total))


def connect(root: Path, memory: str = "2GB", threads: int = 4) -> duckdb.DuckDBPyConnection:
    """DuckDB connection with one view per processed file."""
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory}'")
    con.execute(f"SET threads={int(threads)}")
    con.execute("SET preserve_insertion_order=false")
    tmp = config.INTERIM / "duckdb_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory='{tmp.as_posix()}'")
    for name in ("items", "categories", "users", "interactions"):
        con.execute(
            f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{(root / f'{name}.parquet').as_posix()}')"
        )
    return con


def _rows(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, Any]]:
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]


def _one(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    return _rows(con, sql)[0]


def _val(con: duckdb.DuckDBPyConnection, sql: str) -> Any:
    return con.execute(sql).fetchone()[0]


# --------------------------------------------------------------------------------------
# sections
# --------------------------------------------------------------------------------------


def null_audit(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    """Nulls per column, plus empty strings and empty lists (the other way a value can be missing)."""
    out: list[dict[str, Any]] = []
    for table in ("items", "categories", "users", "interactions"):
        columns = con.execute(f"DESCRIBE {table}").fetchall()
        total = _val(con, f"SELECT count(*) FROM {table}")
        parts = []
        for name, dtype, *_ in columns:
            parts.append(f'count(*) - count("{name}") AS "{name}__null"')
            if dtype == "VARCHAR":
                parts.append(f'count(*) FILTER (WHERE "{name}" = \'\') AS "{name}__empty"')
            elif dtype.endswith("[]"):
                parts.append(f'count(*) FILTER (WHERE len("{name}") = 0) AS "{name}__empty"')
        row = _one(con, f"SELECT {', '.join(parts)} FROM {table}")
        for name, dtype, *_ in columns:
            nulls = int(row[f"{name}__null"])
            empty = row.get(f"{name}__empty")
            out.append(
                {
                    "table": table,
                    "column": name,
                    "dtype": dtype,
                    "rows": int(total),
                    "nulls": nulls,
                    "null_share": nulls / total if total else 0.0,
                    "empty": None if empty is None else int(empty),
                    "empty_share": None if empty is None else (int(empty) / total if total else 0.0),
                }
            )
    return out


def duplicate_audit(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    def extra(table: str, expr: str) -> int:
        """Rows beyond the first in each group of equal `expr`."""
        return int(
            _val(con, f"SELECT count(*) - count(DISTINCT {expr}) FROM {table} WHERE {expr} IS NOT NULL")
        )

    title_norm = "lower(trim(title))"
    return {
        "items_duplicate_item_idx": extra("items", "item_idx"),
        "items_duplicate_parent_asin": extra("items", "parent_asin"),
        "items_sharing_a_title": int(
            _val(
                con,
                f"SELECT coalesce(sum(n), 0) FROM (SELECT count(*) n FROM items GROUP BY {title_norm} HAVING count(*) > 1)",
            )
        ),
        "items_title_groups": int(
            _val(con, f"SELECT count(*) FROM (SELECT 1 FROM items GROUP BY {title_norm} HAVING count(*) > 1)")
        ),
        "items_sharing_title_brand_price": int(
            _val(
                con,
                f"SELECT coalesce(sum(n), 0) FROM (SELECT count(*) n FROM items GROUP BY {title_norm}, brand, price "
                "HAVING count(*) > 1)",
            )
        ),
        "items_sharing_main_image": int(
            _val(
                con,
                "SELECT coalesce(sum(n), 0) FROM (SELECT count(*) n FROM items GROUP BY image_hires HAVING count(*) > 1)",
            )
        ),
        "users_duplicate_user_id": extra("users", "user_id"),
        "categories_duplicate_path": extra("categories", "path"),
        "interactions_duplicate_user_item": int(
            _val(
                con,
                "SELECT count(*) FROM (SELECT 1 FROM interactions GROUP BY user_idx, item_idx HAVING count(*) > 1)",
            )
        ),
    }


def price_audit(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    quant = (
        "count(*) AS items, min(price) AS min, quantile_cont(price, 0.01) AS p01, quantile_cont(price, 0.10) AS p10, "
        "quantile_cont(price, 0.25) AS p25, quantile_cont(price, 0.50) AS median, quantile_cont(price, 0.75) AS p75, "
        "quantile_cont(price, 0.90) AS p90, quantile_cont(price, 0.99) AS p99, max(price) AS max, avg(price) AS mean"
    )
    # Tukey fences on log10(price): prices are roughly log-normal, so fences on the raw scale would
    # flag every expensive category as an outlier
    fenced = """
        WITH q AS (
            SELECT dept, quantile_cont(log10(price), 0.25) AS q1, quantile_cont(log10(price), 0.75) AS q3
            FROM items GROUP BY 1
        )
        SELECT i.dept,
               count(*) FILTER (WHERE log10(i.price) > q.q3 + 1.5 * (q.q3 - q.q1)) AS high_mild,
               count(*) FILTER (WHERE log10(i.price) > q.q3 + 3.0 * (q.q3 - q.q1)) AS high_extreme,
               count(*) FILTER (WHERE log10(i.price) < q.q1 - 1.5 * (q.q3 - q.q1)) AS low_mild,
               count(*) FILTER (WHERE log10(i.price) < q.q1 - 3.0 * (q.q3 - q.q1)) AS low_extreme
        FROM items i JOIN q USING (dept) GROUP BY 1 ORDER BY 1
    """
    per_dept = _rows(con, f"SELECT dept, {quant} FROM items GROUP BY 1 ORDER BY 1")
    fences = {r["dept"]: r for r in _rows(con, fenced)}
    for r in per_dept:
        r.update({k: int(v) for k, v in fences[r["dept"]].items() if k != "dept"})
    counts = _one(
        con,
        """
        SELECT count(*) FILTER (WHERE price < 1) AS under_1,
               count(*) FILTER (WHERE price < 5) AS under_5,
               count(*) FILTER (WHERE price > 500) AS over_500,
               count(*) FILTER (WHERE price > 1000) AS over_1000,
               count(*) FILTER (WHERE price > 5000) AS over_5000,
               count(*) FILTER (WHERE price <= 0 OR price IS NULL) AS non_positive_or_null,
               count(*) FILTER (WHERE round(price * 100) % 100 = 99) AS ending_99
        FROM items
        """,
    )
    return {
        "overall": _one(con, f"SELECT {quant} FROM items"),
        "per_department": per_dept,
        "counts": {k: int(v) for k, v in counts.items()},
        "outliers": {
            k: sum(int(r[k]) for r in per_dept)
            for k in ("high_mild", "high_extreme", "low_mild", "low_extreme")
        },
    }


def timestamp_audit(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    base = _one(
        con,
        f"""
        SELECT min(ts) AS min_ts, max(ts) AS max_ts,
               count(*) FILTER (WHERE ts < {RELEASE_START_MS}) AS before_release_start,
               count(*) FILTER (WHERE ts >= {RELEASE_END_MS}) AS after_release_end,
               count(*) FILTER (WHERE ts < 946684800000) AS before_2000,
               count(*) FILTER (WHERE ts % 1000 = 0) AS whole_second,
               count(*) AS n
        FROM interactions
        """,
    )
    per_year = _rows(
        con,
        "SELECT year(epoch_ms(ts)) AS year, count(*) AS interactions FROM interactions GROUP BY 1 ORDER BY 1",
    )
    ties = _one(
        con,
        """
        SELECT count(*) AS groups, coalesce(sum(n), 0) AS n_rows
        FROM (SELECT count(*) n FROM interactions GROUP BY user_idx, ts HAVING count(*) > 1)
        """,
    )
    users = _one(
        con,
        f"""
        SELECT count(*) FILTER (WHERE first_ts // {DAY_MS} = last_ts // {DAY_MS}) AS single_day_users,
               quantile_cont((last_ts - first_ts) / {DAY_MS}.0, 0.10) AS span_p10,
               quantile_cont((last_ts - first_ts) / {DAY_MS}.0, 0.50) AS span_median,
               quantile_cont((last_ts - first_ts) / {DAY_MS}.0, 0.90) AS span_p90,
               max((last_ts - first_ts) / {DAY_MS}.0) AS span_max
        FROM users
        """,
    )
    busiest = _one(
        con,
        """
        SELECT max(n) AS max_per_user_day, quantile_cont(n, 0.999) AS p999_per_user_day,
               count(*) FILTER (WHERE n > 30) AS user_days_over_30
        FROM (SELECT count(*) n FROM interactions GROUP BY basket_id)
        """,
    )
    return {
        "first": _iso(base["min_ts"]),
        "last": _iso(base["max_ts"]),
        "before_release_start": int(base["before_release_start"]),
        "after_release_end": int(base["after_release_end"]),
        "before_2000": int(base["before_2000"]),
        "whole_second_share": base["whole_second"] / base["n"] if base["n"] else 0.0,
        "per_year": [{"year": int(r["year"]), "interactions": int(r["interactions"])} for r in per_year],
        "same_user_same_timestamp_groups": int(ties["groups"]),
        "same_user_same_timestamp_rows": int(ties["n_rows"]),
        "users_with_single_day_history": int(users["single_day_users"]),
        "history_span_days": {
            "p10": users["span_p10"],
            "median": users["span_median"],
            "p90": users["span_p90"],
            "max": users["span_max"],
        },
        "max_interactions_per_user_day": int(busiest["max_per_user_day"]),
        "p999_interactions_per_user_day": float(busiest["p999_per_user_day"]),
        "user_days_over_30_interactions": int(busiest["user_days_over_30"]),
    }


def category_audit(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    levels = _rows(con, "SELECT level, count(*) AS categories FROM categories GROUP BY 1 ORDER BY 1")
    depth = _rows(
        con, "SELECT len(category_path) AS depth, count(*) AS items FROM items GROUP BY 1 ORDER BY 1"
    )
    leaf = _one(
        con,
        """
        SELECT count(*) AS used_leaves, min(n) AS min, quantile_cont(n, 0.5) AS median,
               quantile_cont(n, 0.9) AS p90, max(n) AS max,
               count(*) FILTER (WHERE n = 1) AS singletons, count(*) FILTER (WHERE n < 5) AS under_5
        FROM (SELECT category_id, count(*) n FROM items GROUP BY 1)
        """,
    )
    per_dept = _rows(
        con,
        """
        SELECT c.dept,
               count(*) FILTER (WHERE c.level = 1) AS level_1,
               count(*) FILTER (WHERE c.level = 2) AS level_2
        FROM categories c GROUP BY 1 ORDER BY 1
        """,
    )
    unused = _val(
        con,
        """
        SELECT count(*) FROM categories c
        WHERE c.category_id NOT IN (SELECT category_id FROM items)
          AND c.category_id NOT IN (SELECT parent_id FROM categories WHERE parent_id IS NOT NULL)
        """,
    )
    return {
        "per_level": [{"level": int(r["level"]), "categories": int(r["categories"])} for r in levels],
        "items_by_path_depth": [{"depth": int(r["depth"]), "items": int(r["items"])} for r in depth],
        "items_per_leaf": {k: (float(v) if k in ("median", "p90") else int(v)) for k, v in leaf.items()},
        "per_department": [{k: (v if k == "dept" else int(v)) for k, v in r.items()} for r in per_dept],
        "leaf_categories_without_items": int(unused),
    }


def check_urls(urls: list[str], workers: int = 8, timeout: float = 20.0) -> list[int | None]:
    """HTTP status per URL (None on a transport error). HEAD first; a ranged GET if HEAD is refused."""

    def one(client: httpx.Client, url: str) -> int | None:
        try:
            r = client.head(url)
            if r.status_code in (403, 405, 501):
                r = client.get(url, headers={"Range": "bytes=0-0"})
            return r.status_code
        except httpx.HTTPError:
            return None

    with (
        httpx.Client(timeout=timeout, headers=_UA, follow_redirects=True) as client,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        return list(pool.map(lambda u: one(client, u), urls))


def image_audit(
    con: duckdb.DuckDBPyConnection, sample: int = 200, seed: int = 0, live: bool = True
) -> dict[str, Any]:
    present = _one(
        con,
        """
        SELECT count(*) AS items,
               count(*) FILTER (WHERE image_large LIKE 'http%') AS with_large,
               count(*) FILTER (WHERE image_hires LIKE 'http%') AS with_hires,
               count(*) FILTER (WHERE image_large LIKE 'https://%' AND image_hires LIKE 'https://%') AS https_both,
               count(*) FILTER (WHERE image_large = image_hires) AS large_equals_hires,
               avg(json_array_length(images_json)) AS gallery_mean,
               count(*) FILTER (WHERE json_array_length(images_json) = 1) AS gallery_of_one,
               max(json_array_length(images_json)) AS gallery_max
        FROM items
        """,
    )
    hosts = _rows(
        con,
        r"""
        SELECT regexp_extract(image_hires, '^https?://([^/]+)/', 1) AS host, count(*) AS items
        FROM items GROUP BY 1 ORDER BY 2 DESC LIMIT 5
        """,
    )
    out: dict[str, Any] = {
        "items": int(present["items"]),
        "with_large": int(present["with_large"]),
        "with_hires": int(present["with_hires"]),
        "https_both": int(present["https_both"]),
        "large_equals_hires": int(present["large_equals_hires"]),
        "gallery_mean": float(present["gallery_mean"]),
        "gallery_of_one": int(present["gallery_of_one"]),
        "gallery_max": int(present["gallery_max"]),
        "hosts": [{"host": r["host"], "items": int(r["items"])} for r in hosts],
        "live_check": None,
    }
    if live and sample > 0:
        rows = con.execute("SELECT image_large, image_hires FROM items ORDER BY item_idx").fetchall()
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(rows), size=min(sample, len(rows)), replace=False)
        checks: dict[str, Any] = {}
        for kind, col in (("large", 0), ("hires", 1)):
            codes = check_urls([rows[i][col] for i in pick])
            ok = sum(1 for c in codes if c in (200, 206))
            lo, hi = wilson(ok, len(codes))
            checks[kind] = {
                "checked": len(codes),
                "ok": ok,
                "success_rate": ok / len(codes) if codes else 0.0,
                "ci_low": lo,
                "ci_high": hi,
                "status_counts": {
                    str(k): v for k, v in sorted(Counter(codes).items(), key=lambda kv: str(kv[0]))
                },
            }
        out["live_check"] = {
            "sampled_items": len(pick),
            "seed": seed,
            "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "method": "HTTP HEAD (ranged GET when HEAD is refused); 200 or 206 counts as available",
            **checks,
        }
    return out


def distribution_audit(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    q = "min({c}) AS min, quantile_cont({c}, 0.25) AS p25, quantile_cont({c}, 0.5) AS median, quantile_cont({c}, 0.75) AS p75, quantile_cont({c}, 0.9) AS p90, quantile_cont({c}, 0.99) AS p99, max({c}) AS max, avg({c}) AS mean"
    per_user = _one(con, f"SELECT {q.format(c='n_interactions')} FROM users")
    user_hist = _rows(
        con,
        """
        SELECT CASE WHEN n_interactions <= 5 THEN '5' WHEN n_interactions <= 7 THEN '6-7'
                    WHEN n_interactions <= 10 THEN '8-10' WHEN n_interactions <= 20 THEN '11-20'
                    WHEN n_interactions <= 50 THEN '21-50' WHEN n_interactions <= 100 THEN '51-100'
                    ELSE '101+' END AS bucket,
               min(n_interactions) AS lo, count(*) AS users
        FROM users GROUP BY 1 ORDER BY 2
        """,
    )
    per_item = _one(con, f"SELECT {q.format(c='n_all')} FROM items")
    item_hist = _rows(
        con,
        """
        SELECT CASE WHEN n_all = 0 THEN '0' WHEN n_all < 5 THEN '1-4' WHEN n_all < 20 THEN '5-19'
                    WHEN n_all < 100 THEN '20-99' WHEN n_all < 500 THEN '100-499'
                    WHEN n_all < 2000 THEN '500-1,999' ELSE '2,000+' END AS bucket,
               min(n_all) AS lo, count(*) AS items, sum(n_all) AS interactions
        FROM items GROUP BY 1 ORDER BY 2
        """,
    )
    counts = np.array([r[0] for r in con.execute("SELECT n_all FROM items").fetchall()], dtype=np.float64)
    ordered = np.sort(counts)[::-1]
    total = ordered.sum()

    def top_share(frac: float) -> float:
        return float(ordered[: max(1, round(len(ordered) * frac))].sum() / total) if total else 0.0

    segments = _rows(
        con,
        """
        SELECT segment, count(*) AS items, sum(n_all) AS interactions, quantile_cont(n_all, 0.5) AS median_interactions,
               count(*) FILTER (WHERE n_train = 0) AS no_training_interactions
        FROM items GROUP BY 1 ORDER BY 1
        """,
    )
    ratings = _rows(
        con,
        "SELECT rating::INTEGER AS rating, count(*) AS interactions FROM interactions GROUP BY 1 ORDER BY 1",
    )
    return {
        "per_user": {k: float(v) for k, v in per_user.items()},
        "per_user_histogram": [{"bucket": r["bucket"], "users": int(r["users"])} for r in user_hist],
        "per_item": {k: float(v) for k, v in per_item.items()},
        "per_item_histogram": [
            {"bucket": r["bucket"], "items": int(r["items"]), "interactions": int(r["interactions"])}
            for r in item_hist
        ],
        "item_gini": gini(counts),
        "top_1pct_items_share": top_share(0.01),
        "top_10pct_items_share": top_share(0.10),
        "segments": [
            {
                "segment": r["segment"],
                "items": int(r["items"]),
                "interactions": int(r["interactions"]),
                "median_interactions": float(r["median_interactions"]),
                "no_training_interactions": int(r["no_training_interactions"]),
            }
            for r in segments
        ],
        "ratings": [{"rating": int(r["rating"]), "interactions": int(r["interactions"])} for r in ratings],
        "mean_rating": float(_val(con, "SELECT avg(rating) FROM interactions")),
    }


def department_audit(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    rows = _rows(
        con,
        """
        WITH x AS (
            SELECT i.dept, count(*) AS interactions, count(DISTINCT x.user_idx) AS users
            FROM interactions x JOIN items i USING (item_idx) GROUP BY 1
        ),
        c AS (
            SELECT dept, count(*) AS items, quantile_cont(price, 0.5) AS median_price,
                   count(DISTINCT category_id) AS leaf_categories,
                   count(*) FILTER (WHERE n_train = 0) AS no_training_interactions,
                   count(*) FILTER (WHERE n_all = 0) AS no_interactions
            FROM items GROUP BY 1
        )
        SELECT c.dept, c.items, coalesce(x.interactions, 0) AS interactions, coalesce(x.users, 0) AS users,
               c.median_price, c.leaf_categories, c.no_training_interactions, c.no_interactions
        FROM c LEFT JOIN x USING (dept) ORDER BY 1
        """,
    )
    total = sum(int(r["interactions"]) for r in rows) or 1
    return [
        {
            "dept": r["dept"],
            "items": int(r["items"]),
            "interactions": int(r["interactions"]),
            "interaction_share": int(r["interactions"]) / total,
            "users": int(r["users"]),
            "median_price": float(r["median_price"]),
            "leaf_categories": int(r["leaf_categories"]),
            "no_training_interactions": int(r["no_training_interactions"]),
            "no_interactions": int(r["no_interactions"]),
        }
        for r in rows
    ]


def split_audit(con: duckdb.DuckDBPyConnection, split: dict[str, Any] | None) -> dict[str, Any]:
    rows = _rows(
        con,
        """
        SELECT split, count(*) AS interactions, count(DISTINCT user_idx) AS users, count(DISTINCT item_idx) AS items,
               min(ts) AS first_ts, max(ts) AS last_ts
        FROM interactions GROUP BY 1 ORDER BY 1
        """,
    )
    total = sum(int(r["interactions"]) for r in rows) or 1
    per_split = [
        {
            "split": SPLIT_NAMES[int(r["split"])],
            "interactions": int(r["interactions"]),
            "share": int(r["interactions"]) / total,
            "users": int(r["users"]),
            "items": int(r["items"]),
            "first": _iso(r["first_ts"]),
            "last": _iso(r["last_ts"]),
        }
        for r in rows
    ]
    users = _one(
        con,
        """
        SELECT count(*) FILTER (WHERE has_test) AS test_users,
               count(*) FILTER (WHERE has_test AND has_before_test) AS test_users_with_history,
               count(*) FILTER (WHERE has_val) AS val_users,
               count(*) FILTER (WHERE has_val AND has_train) AS val_users_with_history,
               count(*) FILTER (WHERE NOT has_train) AS users_without_training_history
        FROM (
            SELECT bool_or(split = 2) AS has_test, bool_or(split < 2) AS has_before_test,
                   bool_or(split = 1) AS has_val, bool_or(split = 0) AS has_train
            FROM interactions GROUP BY user_idx
        )
        """,
    )
    t_val = int(split["t_val_ms"]) if split else None
    t_test = int(split["t_test_ms"]) if split else None
    cold: dict[str, Any] = {
        "items_no_training_interactions": int(_val(con, "SELECT count(*) FROM items WHERE n_train = 0")),
        "items_no_interactions_at_all": int(_val(con, "SELECT count(*) FROM items WHERE n_all = 0")),
        "items_under_5_training_interactions": int(_val(con, "SELECT count(*) FROM items WHERE n_train < 5")),
    }
    if t_val is not None and t_test is not None:
        cold["items_first_seen_in_val"] = int(
            _val(con, f"SELECT count(*) FROM items WHERE first_ts >= {t_val} AND first_ts < {t_test}")
        )
        cold["items_first_seen_in_test"] = int(
            _val(con, f"SELECT count(*) FROM items WHERE first_ts >= {t_test}")
        )
    cold_inter = _one(
        con,
        """
        SELECT count(*) FILTER (WHERE x.split = 1 AND i.n_train = 0) AS val_on_cold,
               count(*) FILTER (WHERE x.split = 1) AS val_total,
               count(*) FILTER (WHERE x.split = 2 AND i.n_train = 0) AS test_on_train_cold,
               count(*) FILTER (WHERE x.split = 2) AS test_total
        FROM interactions x JOIN items i USING (item_idx)
        """,
    )
    cold["val_interactions_on_items_unseen_in_train"] = int(cold_inter["val_on_cold"])
    cold["val_share_on_items_unseen_in_train"] = (
        cold_inter["val_on_cold"] / cold_inter["val_total"] if cold_inter["val_total"] else 0.0
    )
    cold["test_interactions_on_items_unseen_in_train"] = int(cold_inter["test_on_train_cold"])
    cold["test_share_on_items_unseen_in_train"] = (
        cold_inter["test_on_train_cold"] / cold_inter["test_total"] if cold_inter["test_total"] else 0.0
    )
    return {
        "t_val": _iso(t_val),
        "t_test": _iso(t_test),
        "t_val_ms": t_val,
        "t_test_ms": t_test,
        "per_split": per_split,
        "users": {k: int(v) for k, v in users.items()},
        "cold": cold,
    }


def user_department_audit(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    rows = _rows(con, "SELECT n_depts, count(*) AS users FROM users GROUP BY 1 ORDER BY 1")
    total = sum(int(r["users"]) for r in rows) or 1
    multi = sum(int(r["users"]) for r in rows if int(r["n_depts"]) >= 2)
    return {
        "by_department_count": [{"departments": int(r["n_depts"]), "users": int(r["users"])} for r in rows],
        "users_in_2plus_departments": multi,
        "share_in_2plus_departments": multi / total,
    }


def basket_audit(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    rows = _rows(
        con,
        """
        SELECT least(size, 10) AS size, count(*) AS baskets, sum(size) AS interactions
        FROM (SELECT count(*) AS size FROM interactions GROUP BY basket_id) GROUP BY 1 ORDER BY 1
        """,
    )
    total = sum(int(r["baskets"]) for r in rows)
    inter = sum(int(r["interactions"]) for r in rows) or 1
    multi = sum(int(r["baskets"]) for r in rows if int(r["size"]) >= 2)
    multi_inter = sum(int(r["interactions"]) for r in rows if int(r["size"]) >= 2)
    return {
        "rule": "one basket = one user's interactions on one UTC day",
        "total": total,
        "with_2plus_items": multi,
        "share_with_2plus_items": multi / total if total else 0.0,
        "interactions_in_multi_item_baskets": multi_inter,
        "share_of_interactions_in_multi_item_baskets": multi_inter / inter,
        "size_histogram": [
            {"size": ("10+" if int(r["size"]) == 10 else str(int(r["size"]))), "baskets": int(r["baskets"])}
            for r in rows
        ],
    }


def provenance(root: Path) -> dict[str, Any]:
    """Row counts before and after each build step, from stats.json and manifest.json."""
    out: dict[str, Any] = {}
    stats_path, manifest_path = root / "stats.json", root / "manifest.json"
    if stats_path.is_file():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        out["built_at"] = stats.get("built_at")
        out["params"] = stats.get("params", {})
        out["raw_rows_joined"] = stats.get("raw_rows_joined")
        out["after_dedup"] = stats.get("after_dedup")
        out["catalog_selection"] = stats.get("catalog_selection", {})
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        out["dataset_version"] = manifest.get("dataset_version")
        out["files"] = manifest.get("files", {})
        out["sources"] = manifest.get("sources", {})
        out["meta_stream"] = [
            {
                "dept": dept,
                "source_bytes": m.get("source_bytes"),
                "lines_scanned": m.get("lines_scanned"),
                "candidates_wanted": m.get("candidates_wanted"),
                "candidates_found": m.get("candidates_found"),
                "outcome": m.get("outcome", {}),
            }
            for dept, m in sorted(manifest.get("meta_stream", {}).items())
        ]
    return out


# --------------------------------------------------------------------------------------
# entry points
# --------------------------------------------------------------------------------------


def audit(
    root: Path | None = None,
    image_sample: int = 200,
    check_images: bool = True,
    sequential: bool = True,
    validate: bool = True,
    seed: int = 0,
    overlap_path: Path | None = None,
    shuffle_path: Path | None = None,
) -> dict[str, Any]:
    """Measure everything. Returns aggregate numbers only."""
    root = Path(root or config.PROCESSED)
    split_path = root / "split.json"
    split = json.loads(split_path.read_text(encoding="utf-8")) if split_path.is_file() else None
    con = connect(root)
    try:
        n_items = int(_val(con, "SELECT count(*) FROM items"))
        n_users = int(_val(con, "SELECT count(*) FROM users"))
        n_inter = int(_val(con, "SELECT count(*) FROM interactions"))
        result: dict[str, Any] = {
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "overview": {
                "items": n_items,
                "users": n_users,
                "interactions": n_inter,
                "categories": int(_val(con, "SELECT count(*) FROM categories")),
                "departments": int(_val(con, "SELECT count(DISTINCT dept) FROM items")),
                "density": n_inter / (n_items * n_users) if n_items and n_users else 0.0,
            },
            "provenance": provenance(root),
            "nulls": null_audit(con),
            "duplicates": duplicate_audit(con),
            "prices": price_audit(con),
            "timestamps": timestamp_audit(con),
            "categories": category_audit(con),
            "images": image_audit(con, sample=image_sample, seed=seed, live=check_images),
            "distributions": distribution_audit(con),
            "departments": department_audit(con),
            "split": split_audit(con, split),
            "cross_department": user_department_audit(con),
            "baskets": basket_audit(con),
        }
    finally:
        con.close()
    if validate:
        from reco.data.schemas import validate_processed

        report = validate_processed(root)
        result["validation"] = {
            "ok": report.ok,
            "checks": len(report.results),
            "failed": [f"{r.table}: {r.check}" for r in report.failed],
        }
    if sequential:
        from reco.data import seqtest

        result["sequential"] = seqtest.run(root, seed=seed)
    # The same question asked of the trained models (`reco eval seq-shuffle`): read when it was
    # measured on this dataset, since it needs fitted models and the audit does not fit any.
    shuffle_path = Path(shuffle_path or config.ARTIFACTS / "eval" / "seqshuffle.json")
    if shuffle_path.is_file():
        shuffled = json.loads(shuffle_path.read_text(encoding="utf-8"))
        if shuffled.get("rows") and shuffled.get("dataset_version") == result["provenance"].get(
            "dataset_version"
        ):
            result["sequential_models"] = shuffled
    overlap_path = Path(overlap_path or config.INTERIM / "overlap2018.json")
    if overlap_path.is_file():
        overlap = json.loads(overlap_path.read_text(encoding="utf-8"))
        overlap["sources"] = [
            {k: s.get(k) for k in ("category", "source_bytes", "lines_scanned", "matched", "complete")}
            for s in overlap.get("sources", [])
        ]
        probe_path = overlap_path.with_name(f"{overlap_path.stem}_child_probe.json")
        if probe_path.is_file():
            probe = json.loads(probe_path.read_text(encoding="utf-8"))
            overlap["child_probe"] = {
                k: probe.get(k)
                for k in (
                    "measured_at",
                    "categories",
                    "complete",
                    "found_in_2018",
                    "found_by_parent_asin",
                    "found_only_by_child_asin",
                    "child_asins_known",
                    "items_with_known_child_asins",
                    "also_buy",
                    "also_view",
                )
            }
        result["overlap_2018"] = overlap
    return result


def write(
    result: dict[str, Any], card_path: Path | None = None, lab_path: Path | None = None
) -> tuple[Path, Path]:
    """Render the audit to the committed data card and to the Lab document."""
    from reco.data.datacard import lab_document, markdown

    card_path = Path(card_path or config.DOCS / "data-card.md")
    lab_path = Path(lab_path or config.ARTIFACTS / "lab" / f"{LAB_KIND}.json")
    card_path.parent.mkdir(parents=True, exist_ok=True)
    lab_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.write_text(markdown(result), encoding="utf-8", newline="\n")
    lab_path.write_text(json.dumps(lab_document(result), indent=2), encoding="utf-8")
    return card_path, lab_path
