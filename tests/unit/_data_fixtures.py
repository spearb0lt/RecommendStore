"""A tiny, internally consistent copy of `data/processed/`, built in memory for the data tests.

Two departments, a three-level category tree, twelve items, six users. Every denormalised counter
(`n_all`, `n_train`, `n_interactions`, `first_ts`, ...) is derived from the interaction rows, so the
frames pass every schema and cross-file check; a test then breaks exactly one thing.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import polars as pl

DAY = 86_400_000
T0 = 1_500_000_000_000 // DAY * DAY  # a UTC midnight in July 2017
DEPTS = ["electronics", "home"]
DEPT_NAMES = {"electronics": "Electronics", "home": "Home & Kitchen"}
N_ITEMS, N_USERS, PER_USER = 12, 6, 6
T_VAL, T_TEST = T0 + 40 * DAY, T0 + 55 * DAY


def make_frames() -> dict[str, Any]:
    cats = []
    for d, slug in enumerate(DEPTS):
        name = DEPT_NAMES[slug]
        cats.append(
            {"category_id": d, "parent_id": None, "level": 0, "name": name, "dept": slug, "path": name}
        )
    for d, slug in enumerate(DEPTS):
        cats.append(
            {
                "category_id": 2 + d,
                "parent_id": d,
                "level": 1,
                "name": f"Group {d}",
                "dept": slug,
                "path": f"{DEPT_NAMES[slug]} > Group {d}",
            }
        )
    for d, slug in enumerate(DEPTS):
        cats.append(
            {
                "category_id": 4 + d,
                "parent_id": 2 + d,
                "level": 2,
                "name": f"Shelf {d}",
                "dept": slug,
                "path": f"{DEPT_NAMES[slug]} > Group {d} > Shelf {d}",
            }
        )
    cats_df = pl.DataFrame(
        cats, schema_overrides={"category_id": pl.Int32, "parent_id": pl.Int32, "level": pl.Int8}
    )

    rows = []
    for u in range(N_USERS):
        for k in range(PER_USER):
            item = (u + 2 * k) % N_ITEMS if u % 2 == 0 else (u + 2 * k + (k % 2)) % N_ITEMS
            ts = T0 + (u * 2 + k * 10) * DAY + u * 3_600_000 + k * 1000
            rows.append({"user_idx": u, "item_idx": item, "rating": float(1 + (u + k) % 5), "ts": ts})
        # a second interaction on the user's first day, so that some baskets hold two items
        rows.append(
            {"user_idx": u, "item_idx": (u + 11) % N_ITEMS, "rating": 5.0, "ts": T0 + u * 2 * DAY + 7_200_000}
        )
    inter = pl.DataFrame(rows).unique(subset=["user_idx", "item_idx"], keep="first", maintain_order=True)
    inter = inter.with_columns(
        pl.when(pl.col("ts") < T_VAL)
        .then(0)
        .when(pl.col("ts") < T_TEST)
        .then(1)
        .otherwise(2)
        .cast(pl.Int8)
        .alias("split"),
        ((pl.col("user_idx") * 1_000_000 + pl.col("ts") // DAY).rank("dense") - 1)
        .cast(pl.Int32)
        .alias("basket_id"),
    ).select(
        pl.col("user_idx").cast(pl.Int32),
        pl.col("item_idx").cast(pl.Int32),
        pl.col("rating").cast(pl.Float32),
        "ts",
        "split",
        "basket_id",
    )
    inter = inter.sort("ts", "user_idx", "item_idx")

    item_dept = {i: DEPTS[i % 2] for i in range(N_ITEMS)}
    per_item = inter.group_by("item_idx").agg(
        pl.len().cast(pl.Int32).alias("n_all"),
        (pl.col("split") == 0).sum().cast(pl.Int32).alias("n_train"),
        pl.col("ts").min().alias("first_ts"),
        pl.col("ts").filter(pl.col("split") == 0).min().alias("first_train_ts"),
    )
    items = pl.DataFrame(
        [
            {
                "item_idx": i,
                "parent_asin": f"B0{i:08d}",
                "dept": item_dept[i],
                "title": f"Synthetic product number {i}",
                "brand": "" if i == 3 else f"Brand{i % 3}",
                "price": 5.0 + 3.5 * i,
                "category_id": (2 + i % 2) if i == 5 else (4 + i % 2),
                "category_l1_id": 2 + i % 2,
                "category_path": [DEPT_NAMES[item_dept[i]], f"Group {i % 2}"]
                + ([] if i == 5 else [f"Shelf {i % 2}"]),
                "image_large": f"https://img.example/{i}.jpg",
                "image_hires": f"https://img.example/{i}_hd.jpg",
                "images_json": json.dumps(
                    [{"large": f"https://img.example/{i}.jpg", "hires": f"https://img.example/{i}_hd.jpg"}]
                ),
                "features": [] if i == 4 else [f"Feature of {i}"],
                "description": "" if i % 4 == 0 else f"Description {i}",
                "details_json": '{"Material":"Steel"}',
                "rating_avg": 3.0 + (i % 5) * 0.5,
                "rating_count": 10 + i,
                "n_ratings_5core": 5 + i,
                "segment": "head" if i < 8 else "tail",
                "r1": 1,
                "r2": 0,
                "r3": 2,
                "r4": 3,
                "r5": 4,
            }
            for i in range(N_ITEMS)
        ],
        schema_overrides={
            "item_idx": pl.Int32,
            "category_id": pl.Int32,
            "category_l1_id": pl.Int32,
            "rating_count": pl.Int64,
            "n_ratings_5core": pl.Int64,
            "r1": pl.Int32,
            "r2": pl.Int32,
            "r3": pl.Int32,
            "r4": pl.Int32,
            "r5": pl.Int32,
        },
    )
    items = (
        items.join(per_item, on="item_idx", how="left")
        .with_columns(pl.col("n_all", "n_train").fill_null(0))
        .select(*items.columns, "n_train", "first_train_ts", "n_all", "first_ts")
        .sort("item_idx")
    )

    depts_of = (
        inter.join(items.select("item_idx", "dept"), on="item_idx")
        .group_by("user_idx")
        .agg(pl.col("dept").n_unique().cast(pl.Int32).alias("n_depts"))
    )
    users = (
        inter.group_by("user_idx")
        .agg(
            pl.len().cast(pl.Int32).alias("n_interactions"),
            pl.col("ts").min().alias("first_ts"),
            pl.col("ts").max().alias("last_ts"),
        )
        .join(depts_of, on="user_idx")
        .with_columns(pl.format("AUSER{}XYZ", pl.col("user_idx")).alias("user_id"))
        .select("user_idx", "user_id", "n_interactions", "n_depts", "first_ts", "last_ts")
        .sort("user_idx")
    )
    per_split = dict(inter.group_by("split").agg(pl.len()).iter_rows())
    split = {
        "t_val_ms": T_VAL,
        "t_test_ms": T_TEST,
        "t_val": "2017-08-23",
        "t_test": "2017-09-07",
        "interactions": {
            "train": per_split.get(0, 0),
            "val": per_split.get(1, 0),
            "test": per_split.get(2, 0),
        },
    }
    stats = {
        "built_at": "2026-01-01T00:00:00+00:00",
        "params": {"quota_per_department": 6, "tail_fraction": 0.3, "seed": 7, "min_user_interactions": 5},
        "items": items.height,
        "categories": cats_df.height,
        "users": users.height,
        "interactions": inter.height,
        "raw_rows_joined": inter.height + 3,
        "after_dedup": inter.height + 3,
        "catalog_selection": {d: {"kept_head": 4, "kept_tail": 2} for d in DEPTS},
    }
    return {
        "items": items,
        "categories": cats_df,
        "users": users,
        "interactions": inter,
        "split": split,
        "stats": stats,
    }


def write_processed(root: Path, frames: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write the frames as a processed directory, with split.json, stats.json and manifest.json."""
    frames = frames or make_frames()
    root.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in ("items", "categories", "users", "interactions"):
        path = root / f"{name}.parquet"
        frames[name].write_parquet(path)
        files[path.name] = {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (root / "split.json").write_text(json.dumps(frames["split"]))
    (root / "stats.json").write_text(json.dumps(frames["stats"]))
    manifest = {
        "files": files,
        "dataset_version": "synthetic0001",
        "sources": {},
        "meta_stream": {
            d: {
                "source_bytes": 1000,
                "lines_scanned": 50,
                "candidates_wanted": 10,
                "candidates_found": 10,
                "outcome": {"ok": 7, "no_price": 2, "no_hires_photo": 1},
            }
            for d in DEPTS
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return frames
