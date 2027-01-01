"""Build the store catalog and interaction log from Amazon Reviews 2023.

Pipeline (each step is idempotent and writes a small stats file):

    ratings     download the official 5-core rating CSVs                      (about 1 GB, kept)
    candidates  pick candidate items per department by interaction count      (DuckDB, out of core)
    meta        stream each metadata file, keep candidates that pass the      (7.8 GB streamed,
                quality rules, write compact JSONL                             nothing raw stored)
    build       final catalog, category tree, interactions, baskets,
                global temporal split, manifest and statistics

Catalog rules (PLAN.md section 6.2):
  1. an item needs a title, a positive price, a hi-res photo and a category path of depth >= 2
  2. about `quota` items per department
  3. about 70% of them from the most-interacted items, 30% sampled from the rest (a real long tail)
  4. interactions are kept for catalog items only; users need >= `min_user_interactions` of them
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import orjson

from reco import config
from reco.data.download import fetch_file, iter_gzip_lines, remote_size
from reco.data.sources import DEPARTMENTS, Department, meta_url, ratings_5core_url

RAW_RATINGS = config.RAW / "amazon2023" / "5core"
META_DIR = config.INTERIM / "meta"
CANDIDATES = config.INTERIM / "candidates.parquet"

_ASIN_RE = re.compile(rb'"parent_asin":\s*"([^"]+)"')
_print_lock = threading.Lock()


def _log(msg: str) -> None:
    with _print_lock:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def ratings_path(dept: Department) -> Path:
    return RAW_RATINGS / f"{dept.slug}.csv.gz"


# --------------------------------------------------------------------------------------
# step 1: ratings
# --------------------------------------------------------------------------------------


def fetch_ratings() -> None:
    def one(dept: Department) -> None:
        url = ratings_5core_url(dept.amazon_category)
        dest = ratings_path(dept)
        t0 = time.time()
        fetch_file(url, dest)
        _log(f"ratings {dept.slug}: {dest.stat().st_size / 1e6:.0f} MB in {time.time() - t0:.0f}s")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(one, DEPARTMENTS))


def _ratings_sql(dept: Department) -> str:
    path = ratings_path(dept).as_posix()
    return (
        f"read_csv('{path}', header=true, "
        "columns={'user_id':'VARCHAR','parent_asin':'VARCHAR','rating':'DOUBLE','timestamp':'BIGINT'})"
    )


def _connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET memory_limit='6GB'")
    con.execute("SET threads=8")
    tmp = config.INTERIM / "duckdb_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory='{tmp.as_posix()}'")
    return con


# --------------------------------------------------------------------------------------
# step 2: candidates
# --------------------------------------------------------------------------------------


def select_candidates(
    quota: int = 6000, oversample: float = 5.0, tail_frac: float = 0.3, seed: int = 7
) -> None:
    """Choose which items to look up in the metadata stream.

    The metadata rules reject roughly 55% to 75% of items (mostly for a missing price), so we
    over-select by `oversample` and trim to `quota` once we know which ones passed.
    """
    n_head = math.ceil(quota * (1 - tail_frac) * oversample)
    n_tail = math.ceil(quota * tail_frac * oversample)
    con = _connect()
    con.execute(
        "CREATE TABLE cand (dept VARCHAR, parent_asin VARCHAR, n_ratings BIGINT, segment VARCHAR, pop_rank BIGINT)"
    )
    for dept in DEPARTMENTS:
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE counts AS
            SELECT parent_asin, count(*) AS n_ratings FROM {_ratings_sql(dept)} GROUP BY 1
            """
        )
        con.execute(
            f"""
            INSERT INTO cand
            WITH ranked AS (
                SELECT parent_asin, n_ratings,
                       row_number() OVER (ORDER BY n_ratings DESC, parent_asin) AS pop_rank
                FROM counts
                WHERE parent_asin NOT IN (SELECT parent_asin FROM cand)   -- an item lives in one department
            ),
            head AS (SELECT *, 'head' AS segment FROM ranked WHERE pop_rank <= {n_head}),
            tail AS (
                SELECT *, 'tail' AS segment FROM ranked WHERE pop_rank > {n_head}
                ORDER BY hash(parent_asin || '{seed}') LIMIT {n_tail}
            )
            SELECT '{dept.slug}', parent_asin, n_ratings, segment, pop_rank FROM head
            UNION ALL
            SELECT '{dept.slug}', parent_asin, n_ratings, segment, pop_rank FROM tail
            """
        )
        total = con.execute("SELECT count(*) FROM counts").fetchone()[0]
        _log(f"candidates {dept.slug}: {total:,} items in 5-core, selected head={n_head:,} tail={n_tail:,}")
    CANDIDATES.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY cand TO '{CANDIDATES.as_posix()}' (FORMAT PARQUET)")
    summary = con.execute("SELECT dept, segment, count(*) FROM cand GROUP BY 1,2 ORDER BY 1,2").fetchall()
    (config.INTERIM / "candidates.stats.json").write_text(
        json.dumps(
            {
                "quota": quota,
                "oversample": oversample,
                "tail_frac": tail_frac,
                "seed": seed,
                "selected": [{"dept": d, "segment": s, "n": n} for d, s, n in summary],
            },
            indent=2,
        )
    )


# --------------------------------------------------------------------------------------
# step 3: metadata stream
# --------------------------------------------------------------------------------------


def _text(value: Any, limit: int) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        value = " ".join(str(v) for v in value if v)
    return " ".join(str(value).split())[:limit]


def _pick_images(images: Any) -> tuple[str | None, str | None, list[dict[str, str]]]:
    """Return (main_large, main_hires, gallery). A photo counts only if it has a hi-res URL."""
    if not isinstance(images, list):
        return None, None, []
    gallery: list[dict[str, str]] = []
    main: dict[str, str] | None = None
    for img in images:
        if not isinstance(img, dict):
            continue
        hires = img.get("hi_res")
        large = img.get("large")
        if not (isinstance(hires, str) and hires.startswith("http")):
            continue
        entry = {
            "large": large if isinstance(large, str) and large.startswith("http") else hires,
            "hires": hires,
        }
        gallery.append(entry)
        if main is None and img.get("variant") == "MAIN":
            main = entry
    if not gallery:
        return None, None, []
    if main is None:
        main = gallery[0]
    gallery = [main] + [g for g in gallery if g is not main]
    return main["large"], main["hires"], gallery[:6]


def clean_item(obj: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """Apply the catalog quality rules. Returns (clean_record, reason); record is None if rejected."""
    title = _text(obj.get("title"), 300)
    if len(title) < 5:
        return None, "no_title"
    price = obj.get("price")
    if isinstance(price, str):
        try:
            price = float(price.replace("$", "").replace(",", "").strip())
        except ValueError:
            price = None
    if not isinstance(price, int | float) or not math.isfinite(price) or price <= 0 or price > 20000:
        return None, "no_price"
    large, hires, gallery = _pick_images(obj.get("images"))
    if not hires:
        return None, "no_hires_photo"
    cats = [c.strip() for c in (obj.get("categories") or []) if isinstance(c, str) and c.strip()]
    if len(cats) < 2:
        return None, "no_category_path"
    details_raw = obj.get("details") if isinstance(obj.get("details"), dict) else {}
    details: dict[str, str] = {}
    for key, value in details_raw.items():
        if isinstance(value, str | int | float) and not isinstance(value, bool):
            sval = _text(value, 200)
            if sval and len(details) < 24:
                details[_text(key, 60)] = sval
    brand = _text(details_raw.get("Brand") or details_raw.get("Manufacturer") or obj.get("store"), 80)
    features = [_text(f, 400) for f in (obj.get("features") or []) if isinstance(f, str) and f.strip()][:10]
    rating = obj.get("average_rating")
    n_rating = obj.get("rating_number")
    return (
        {
            "parent_asin": obj["parent_asin"],
            "title": title,
            "brand": brand,
            "price": round(float(price), 2),
            "categories": cats[:6],
            "image_large": large,
            "image_hires": hires,
            "images": gallery,
            "features": features,
            "description": _text(obj.get("description"), 4000),
            "details": details,
            "rating_avg": float(rating) if isinstance(rating, int | float) else None,
            "rating_count": int(n_rating) if isinstance(n_rating, int | float) else 0,
        },
        "ok",
    )


def stream_meta(dept: Department, force: bool = False) -> dict[str, Any]:
    """Stream one department's metadata file and keep the candidates that pass the rules."""
    META_DIR.mkdir(parents=True, exist_ok=True)
    out_path = META_DIR / f"{dept.slug}.jsonl"
    stats_path = META_DIR / f"{dept.slug}.stats.json"
    if stats_path.exists() and out_path.exists() and not force:
        return json.loads(stats_path.read_text())

    con = duckdb.connect()
    wanted = {
        row[0].encode()
        for row in con.execute(
            f"SELECT parent_asin FROM read_parquet('{CANDIDATES.as_posix()}') WHERE dept = ?", [dept.slug]
        ).fetchall()
    }
    con.close()

    url = meta_url(dept.amazon_category)
    total = remote_size(url) or 0
    done = 0
    last = time.time()
    t0 = last

    def progress(n: int) -> None:
        nonlocal done, last
        done += n
        now = time.time()
        if now - last > 45:
            last = now
            pct = 100 * done / total if total else 0
            _log(
                f"meta {dept.slug}: {done / 1e6:,.0f}/{total / 1e6:,.0f} MB ({pct:.0f}%), {done / 1e6 / (now - t0):.1f} MB/s"
            )

    reasons: Counter[str] = Counter()
    scanned = 0
    seen: set[bytes] = set()
    tmp_path = out_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("wb") as fh:
        for line in iter_gzip_lines(url, on_progress=progress):
            scanned += 1
            m = _ASIN_RE.search(line)
            if not m:
                reasons["no_parent_asin"] += 1
                continue
            asin = m.group(1)
            if asin not in wanted or asin in seen:
                continue
            try:
                obj = orjson.loads(line)
            except orjson.JSONDecodeError:
                reasons["bad_json"] += 1
                continue
            if obj.get("parent_asin", "").encode() != asin:
                # the regex matched a nested field; trust the parsed value
                asin = str(obj.get("parent_asin", "")).encode()
                if asin not in wanted or asin in seen:
                    continue
            seen.add(asin)
            record, reason = clean_item(obj)
            reasons[reason] += 1
            if record is not None:
                fh.write(orjson.dumps(record) + b"\n")
    tmp_path.replace(out_path)
    stats = {
        "dept": dept.slug,
        "source_url": url,
        "source_bytes": total,
        "lines_scanned": scanned,
        "candidates_wanted": len(wanted),
        "candidates_found": len(seen),
        "outcome": dict(reasons),
        "seconds": round(time.time() - t0, 1),
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    stats_path.write_text(json.dumps(stats, indent=2))
    _log(
        f"meta {dept.slug}: done, kept {reasons['ok']:,} of {len(seen):,} candidates in {stats['seconds']:.0f}s"
    )
    return stats


def stream_all_meta(workers: int = 3, force: bool = False) -> None:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # smallest first so results appear early
        order = sorted(DEPARTMENTS, key=lambda d: remote_size(meta_url(d.amazon_category)) or 0)
        list(pool.map(lambda d: stream_meta(d, force=force), order))


# --------------------------------------------------------------------------------------
# step 4: build
# --------------------------------------------------------------------------------------


def _stable_unit(key: str, seed: int) -> float:
    """Deterministic pseudo-random number in [0, 1) from a string key."""
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _choose_items(
    dept: Department, quota: int, tail_frac: float, seed: int, cand: dict[str, tuple[int, str, int]]
):
    """Pick the final items for one department from the metadata survivors."""
    path = META_DIR / f"{dept.slug}.jsonl"
    rows = [orjson.loads(line) for line in path.read_bytes().splitlines() if line]
    for r in rows:
        r["n_ratings_5core"], r["segment"], r["pop_rank"] = cand[r["parent_asin"]]
    head = sorted((r for r in rows if r["segment"] == "head"), key=lambda r: r["pop_rank"])
    tail = sorted(
        (r for r in rows if r["segment"] == "tail"), key=lambda r: _stable_unit(r["parent_asin"], seed)
    )
    n_tail = min(len(tail), round(quota * tail_frac))
    n_head = min(len(head), quota - n_tail)
    if n_head + n_tail < quota:  # not enough of one kind: top up from the other
        n_tail = min(len(tail), quota - n_head)
    chosen = head[:n_head] + tail[:n_tail]
    return chosen, {
        "survivors_head": len(head),
        "survivors_tail": len(tail),
        "kept_head": n_head,
        "kept_tail": n_tail,
    }


def build(
    quota: int = 6000,
    tail_frac: float = 0.3,
    seed: int = 7,
    min_user_interactions: int = 5,
    val_quantile: float = 0.80,
    test_quantile: float = 0.90,
) -> dict[str, Any]:
    """Assemble the processed dataset under data/processed/."""
    out = config.PROCESSED
    out.mkdir(parents=True, exist_ok=True)
    con = _connect()

    cand_rows = con.execute(
        f"SELECT parent_asin, n_ratings, segment, pop_rank FROM read_parquet('{CANDIDATES.as_posix()}')"
    ).fetchall()
    cand = {a: (int(n), s, int(r)) for a, n, s, r in cand_rows}

    # ---- catalog -------------------------------------------------------------------
    items: list[dict[str, Any]] = []
    choose_stats: dict[str, Any] = {}
    for dept in DEPARTMENTS:
        chosen, st = _choose_items(dept, quota, tail_frac, seed, cand)
        choose_stats[dept.slug] = st
        for r in chosen:
            r["dept"] = dept.slug
        items.extend(chosen)
        _log(f"catalog {dept.slug}: {st}")

    # category tree: level 0 is the department; levels 1 and 2 come from the dataset path
    nodes: dict[tuple[str, ...], int] = {}
    cat_rows: list[dict[str, Any]] = []

    def node_id(path: tuple[str, ...], dept_name: str) -> int:
        if path in nodes:
            return nodes[path]
        parent = node_id(path[:-1], dept_name) if len(path) > 1 else None
        nid = len(nodes)
        nodes[path] = nid
        cat_rows.append(
            {
                "category_id": nid,
                "parent_id": parent,
                "level": len(path) - 1,
                "name": dept_name if len(path) == 1 else path[-1],
                "dept": path[0],
                "path": " > ".join((dept_name, *path[1:])),
            }
        )
        return nid

    dept_names = {d.slug: d.name for d in DEPARTMENTS}
    for d in DEPARTMENTS:  # stable ids for the departments themselves
        node_id((d.slug,), d.name)
    for idx, r in enumerate(items):
        sub = [c for c in r["categories"][1:3]]
        full = (r["dept"], *sub)
        r["item_idx"] = idx
        r["category_id"] = node_id(full, dept_names[r["dept"]])
        r["category_l1_id"] = node_id(full[:2], dept_names[r["dept"]])
        r["category_path"] = [dept_names[r["dept"]], *sub]

    import polars as pl

    items_df = pl.DataFrame(
        {
            "item_idx": [r["item_idx"] for r in items],
            "parent_asin": [r["parent_asin"] for r in items],
            "dept": [r["dept"] for r in items],
            "title": [r["title"] for r in items],
            "brand": [r["brand"] for r in items],
            "price": [r["price"] for r in items],
            "category_id": [r["category_id"] for r in items],
            "category_l1_id": [r["category_l1_id"] for r in items],
            "category_path": [r["category_path"] for r in items],
            "image_large": [r["image_large"] for r in items],
            "image_hires": [r["image_hires"] for r in items],
            "images_json": [orjson.dumps(r["images"]).decode() for r in items],
            "features": [r["features"] for r in items],
            "description": [r["description"] for r in items],
            "details_json": [orjson.dumps(r["details"]).decode() for r in items],
            "rating_avg": [r["rating_avg"] for r in items],
            "rating_count": [r["rating_count"] for r in items],
            "n_ratings_5core": [r["n_ratings_5core"] for r in items],
            "segment": [r["segment"] for r in items],
        },
        schema_overrides={"item_idx": pl.Int32, "category_id": pl.Int32, "category_l1_id": pl.Int32},
    )
    cats_df = pl.DataFrame(
        cat_rows, schema_overrides={"category_id": pl.Int32, "parent_id": pl.Int32, "level": pl.Int8}
    )

    # ---- interactions --------------------------------------------------------------
    con.register("items_py", items_df.select("item_idx", "parent_asin", "dept").to_arrow())
    con.execute("CREATE TABLE items AS SELECT * FROM items_py")
    union = " UNION ALL ".join(f"SELECT * FROM {_ratings_sql(d)}" for d in DEPARTMENTS)
    con.execute(
        f"""
        CREATE TABLE raw AS
        SELECT r.user_id, i.item_idx, i.dept, r.rating, r.timestamp AS ts
        FROM ({union}) r JOIN items i USING (parent_asin)
        """
    )
    n_raw = con.execute("SELECT count(*) FROM raw").fetchone()[0]
    # one row per (user, item): keep the earliest review
    con.execute(
        """
        CREATE TABLE dedup AS
        SELECT user_id, item_idx, dept, arg_min(rating, ts) AS rating, min(ts) AS ts
        FROM raw GROUP BY 1, 2, 3
        """
    )
    n_dedup = con.execute("SELECT count(*) FROM dedup").fetchone()[0]
    con.execute(
        f"""
        CREATE TABLE users AS
        SELECT user_id, (row_number() OVER (ORDER BY user_id) - 1)::INTEGER AS user_idx,
               n::INTEGER AS n_interactions, n_depts::INTEGER AS n_depts, first_ts, last_ts
        FROM (
            SELECT user_id, count(*) AS n, count(DISTINCT dept) AS n_depts, min(ts) AS first_ts, max(ts) AS last_ts
            FROM dedup GROUP BY 1 HAVING count(*) >= {int(min_user_interactions)}
        )
        """
    )
    con.execute(
        """
        CREATE TABLE inter0 AS
        SELECT u.user_idx, d.item_idx, d.rating::FLOAT AS rating, d.ts
        FROM dedup d JOIN users u USING (user_id)
        """
    )
    t_val, t_test = con.execute(
        f"SELECT quantile_cont(ts, {val_quantile}), quantile_cont(ts, {test_quantile}) FROM inter0"
    ).fetchone()
    day = 86_400_000
    t_val = int(t_val // day * day)  # floor to a UTC day boundary so the cut is easy to state
    t_test = int(t_test // day * day)
    con.execute(
        f"""
        CREATE TABLE inter AS
        SELECT user_idx, item_idx, rating, ts,
               (CASE WHEN ts < {t_val} THEN 0 WHEN ts < {t_test} THEN 1 ELSE 2 END)::TINYINT AS split,
               (dense_rank() OVER (ORDER BY user_idx, ts // {day}) - 1)::INTEGER AS basket_id
        FROM inter0
        ORDER BY ts, user_idx, item_idx
        """
    )

    # rating histogram per item from the full 5-core files (all reviewers, not only kept users)
    con.execute(
        """
        CREATE TABLE hist AS
        SELECT item_idx,
               count(*) FILTER (WHERE rating = 1)::INTEGER AS r1, count(*) FILTER (WHERE rating = 2)::INTEGER AS r2,
               count(*) FILTER (WHERE rating = 3)::INTEGER AS r3, count(*) FILTER (WHERE rating = 4)::INTEGER AS r4,
               count(*) FILTER (WHERE rating = 5)::INTEGER AS r5
        FROM raw GROUP BY 1
        """
    )
    # per-item statistics from the TRAINING period only (leak-free popularity and age)
    con.execute(
        """
        CREATE TABLE item_stats AS
        SELECT i.item_idx,
               coalesce(s.n_train, 0)::INTEGER AS n_train,
               s.first_ts AS first_train_ts,
               coalesce(a.n_all, 0)::INTEGER AS n_all,
               a.first_ts AS first_ts
        FROM items i
        LEFT JOIN (SELECT item_idx, count(*) AS n_train, min(ts) AS first_ts FROM inter WHERE split = 0 GROUP BY 1) s USING (item_idx)
        LEFT JOIN (SELECT item_idx, count(*) AS n_all, min(ts) AS first_ts FROM inter GROUP BY 1) a USING (item_idx)
        """
    )

    con.execute(
        f"COPY inter TO '{(out / 'interactions.parquet').as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    con.execute(
        f"COPY (SELECT user_idx, user_id, n_interactions, n_depts, first_ts, last_ts FROM users ORDER BY user_idx) "
        f"TO '{(out / 'users.parquet').as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    hist = con.sql("SELECT * FROM hist ORDER BY item_idx").pl()
    stats_df = con.sql("SELECT * FROM item_stats ORDER BY item_idx").pl()
    items_df = (
        items_df.join(hist, on="item_idx", how="left")
        .join(stats_df, on="item_idx", how="left")
        .with_columns(pl.col("r1", "r2", "r3", "r4", "r5").fill_null(0))
        .sort("item_idx")
    )
    items_df.write_parquet(out / "items.parquet", compression="zstd")
    cats_df.write_parquet(out / "categories.parquet", compression="zstd")

    # ---- statistics for the data card ------------------------------------------------
    def one(sql: str):
        return con.execute(sql).fetchone()

    n_users, n_inter = one("SELECT count(*) FROM users")[0], one("SELECT count(*) FROM inter")[0]
    per_split = dict(con.execute("SELECT split, count(*) FROM inter GROUP BY 1 ORDER BY 1").fetchall())
    users_split = dict(
        con.execute("SELECT split, count(DISTINCT user_idx) FROM inter GROUP BY 1 ORDER BY 1").fetchall()
    )
    cross = con.execute("SELECT n_depts, count(*) FROM users GROUP BY 1 ORDER BY 1").fetchall()
    per_dept = con.execute(
        """
        SELECT i.dept, count(DISTINCT i.item_idx) AS items, count(x.item_idx) AS interactions
        FROM items i LEFT JOIN inter x USING (item_idx) GROUP BY 1 ORDER BY 1
        """
    ).fetchall()
    basket_sizes = con.execute(
        "SELECT size, count(*) FROM (SELECT basket_id, count(*) AS size FROM inter GROUP BY 1) GROUP BY 1 ORDER BY 1"
    ).fetchall()
    ts_min, ts_max = one("SELECT min(ts), max(ts) FROM inter")
    cold_items = one("SELECT count(*) FROM item_stats WHERE n_train = 0")[0]
    never = one("SELECT count(*) FROM item_stats WHERE n_all = 0")[0]
    test_users_with_history = one(
        "SELECT count(*) FROM (SELECT user_idx FROM inter GROUP BY 1 HAVING bool_or(split = 2) AND bool_or(split < 2))"
    )[0]
    test_users_total = one("SELECT count(DISTINCT user_idx) FROM inter WHERE split = 2")[0]
    user_len = one(
        "SELECT quantile_cont(n_interactions, 0.5), quantile_cont(n_interactions, 0.9), max(n_interactions), avg(n_interactions) FROM users"
    )
    price_q = [
        {"dept": d, "p10": round(a, 2), "median": round(b, 2), "p90": round(c, 2)}
        for d, a, b, c in items_df.group_by("dept")
        .agg(
            pl.col("price").quantile(0.1).alias("p10"),
            pl.col("price").quantile(0.5).alias("p50"),
            pl.col("price").quantile(0.9).alias("p90"),
        )
        .sort("dept")
        .iter_rows()
    ]

    def iso(ms: int | None) -> str | None:
        return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%d") if ms is not None else None

    multi_baskets = sum(n for size, n in basket_sizes if size >= 2)
    stats = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "params": {
            "quota_per_department": quota,
            "tail_fraction": tail_frac,
            "seed": seed,
            "min_user_interactions": min_user_interactions,
            "val_quantile": val_quantile,
            "test_quantile": test_quantile,
        },
        "items": len(items),
        "categories": len(cat_rows),
        "users": n_users,
        "interactions": n_inter,
        "density": n_inter / (n_users * len(items)) if n_users else 0.0,
        "raw_rows_joined": n_raw,
        "after_dedup": n_dedup,
        "time_range": [iso(ts_min), iso(ts_max)],
        "split": {
            "t_val_ms": t_val,
            "t_test_ms": t_test,
            "t_val": iso(t_val),
            "t_test": iso(t_test),
            "interactions": {
                "train": per_split.get(0, 0),
                "val": per_split.get(1, 0),
                "test": per_split.get(2, 0),
            },
            "users_active": {
                "train": users_split.get(0, 0),
                "val": users_split.get(1, 0),
                "test": users_split.get(2, 0),
            },
            "test_users_total": test_users_total,
            "test_users_with_history": test_users_with_history,
        },
        "users_by_department_count": {str(k): v for k, v in cross},
        "users_in_2plus_departments": sum(v for k, v in cross if k >= 2),
        "per_department": [{"dept": d, "items": i, "interactions": n} for d, i, n in per_dept],
        "catalog_selection": choose_stats,
        "items_with_no_training_interactions": cold_items,
        "items_with_no_interactions_at_all": never,
        "interactions_per_user": {
            "median": user_len[0],
            "p90": user_len[1],
            "max": user_len[2],
            "mean": user_len[3],
        },
        "baskets": {
            "total": sum(n for _, n in basket_sizes),
            "with_2plus_items": multi_baskets,
            "size_histogram": {str(s): n for s, n in basket_sizes[:12]},
        },
        "price_quantiles": price_q,
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    (out / "split.json").write_text(json.dumps(stats["split"], indent=2))

    manifest = {"files": {}}
    for name in ("items.parquet", "categories.parquet", "users.parquet", "interactions.parquet"):
        p = out / name
        manifest["files"][name] = {
            "bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
    manifest["sources"] = {
        d.slug: {"ratings": ratings_5core_url(d.amazon_category), "meta": meta_url(d.amazon_category)}
        for d in DEPARTMENTS
    }
    manifest["meta_stream"] = {
        d.slug: json.loads((META_DIR / f"{d.slug}.stats.json").read_text()) for d in DEPARTMENTS
    }
    manifest["dataset_version"] = hashlib.sha256(
        "".join(v["sha256"] for v in manifest["files"].values()).encode()
    ).hexdigest()[:12]
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    _log(
        f"build done: {len(items):,} items, {n_users:,} users, {n_inter:,} interactions, "
        f"version {manifest['dataset_version']}"
    )
    return stats
