"""Load the processed catalog (items and categories) and the review text into the database. Safe to
run again: rows are upserted, so carts and orders that reference items stay valid."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from reco import config
from recoapi.models import Category, Item, Review


def _upsert(db: Session, model, rows: list[dict[str, Any]], key: str) -> None:
    if not rows:
        return
    dialect = db.get_bind().dialect.name
    if dialect == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    elif dialect == "sqlite":
        from sqlalchemy.dialects.sqlite import insert
    else:  # pragma: no cover - only two dialects are supported
        raise RuntimeError(f"unsupported database dialect: {dialect}")
    stmt = insert(model).values(rows)
    update = {c: stmt.excluded[c] for c in rows[0] if c != key}
    db.execute(stmt.on_conflict_do_update(index_elements=[key], set_=update))


def _item_row(r: dict[str, Any]) -> dict[str, Any]:
    images = json.loads(r["images_json"]) if r.get("images_json") else []
    details = json.loads(r["details_json"]) if r.get("details_json") else {}
    first = r.get("first_ts")
    return {
        "id": int(r["item_idx"]),
        "parent_asin": r["parent_asin"],
        "title": r["title"],
        "brand": r["brand"] or "",
        "dept": r["dept"],
        "category_id": int(r["category_id"]),
        "category_path": list(r["category_path"] or []),
        "price": float(r["price"]),
        "rating_avg": None if r["rating_avg"] is None else float(r["rating_avg"]),
        "rating_count": int(r["rating_count"] or 0),
        "image_large": r["image_large"] or "",
        "image_hires": r["image_hires"] or r["image_large"] or "",
        "images": images,
        "features": list(r["features"] or []),
        "description": r["description"] or "",
        "details": {str(k): str(v) for k, v in details.items()},
        "rating_histogram": {str(s): int(r.get(f"r{s}") or 0) for s in range(1, 6)},
        "first_seen_at": datetime.fromtimestamp(first / 1000, UTC) if first else None,
        "is_active": True,
    }


def load_catalog(
    factory: sessionmaker[Session],
    root: Path | None = None,
    frames: tuple[pl.DataFrame, pl.DataFrame] | None = None,
    batch: int = 1000,
) -> dict[str, int]:
    if frames is None:
        root = Path(root or config.PROCESSED)
        items = pl.read_parquet(root / "items.parquet")
        cats = pl.read_parquet(root / "categories.parquet")
    else:
        items, cats = frames
    with factory() as db:
        # parents before children, so the self-referencing foreign key is satisfied
        for level in sorted(set(cats["level"].to_list())):
            rows = [
                {"id": int(c["category_id"]), "parent_id": None if c["parent_id"] is None else int(c["parent_id"]),
                 "name": c["name"], "level": int(c["level"]), "dept": c["dept"], "path": c["path"]}
                for c in cats.filter(pl.col("level") == level).iter_rows(named=True)
            ]  # fmt: skip
            for i in range(0, len(rows), batch):
                _upsert(db, Category, rows[i : i + batch], "id")
        db.flush()
        n = 0
        for chunk in items.iter_slices(batch):
            _upsert(db, Item, [_item_row(r) for r in chunk.iter_rows(named=True)], "id")
            n += chunk.height
        db.commit()
    return {"categories": cats.height, "items": n}


def _review_row(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": int(r["review_id"]),
        "item_id": int(r["item_idx"]),
        "dataset_user_id": (r["user_id"] or "")[:64],
        "rating": float(r["rating"]),
        "title": r["title"] or "",
        "text": r["text"] or "",
        "created_at": datetime.fromtimestamp(int(r["ts"]) / 1000, UTC),
        "verified": bool(r["verified"]),
        "helpful_votes": int(r["helpful_votes"] or 0),
    }


def load_reviews(
    factory: sessionmaker[Session],
    root: Path | None = None,
    frame: pl.DataFrame | None = None,
    batch: int = 2000,
    prune: bool = True,
) -> dict[str, int]:
    """Upsert `reviews.parquet` (written by `reco data reviews`) into the `reviews` table.

    The primary key is the file's `review_id` (item index * 1000 + rank), so loading the same file
    twice changes nothing and loading a newer extraction overwrites rank by rank. With `prune`, rows
    of the loaded items that the file no longer contains are deleted; items the file does not
    mention are left alone, so departments can be loaded one at a time. Reviews of items missing
    from the `items` table are skipped and counted.
    """
    if frame is None:
        import pyarrow.parquet as pq

        path = Path(root or config.PROCESSED) / "reviews.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"{path} does not exist; run `reco data reviews` first")
        chunks = (pl.from_arrow(b) for b in pq.ParquetFile(path).iter_batches(batch_size=batch))
    else:
        chunks = frame.iter_slices(batch)
    loaded: dict[int, set[int]] = {}  # item id -> review ids in the file
    skipped = pruned = n = 0
    with factory() as db:
        known = set(db.scalars(select(Item.id)).all())
        for chunk in chunks:
            rows = []
            for r in chunk.iter_rows(named=True):
                if int(r["item_idx"]) not in known:
                    skipped += 1
                    continue
                row = _review_row(r)
                loaded.setdefault(row["item_id"], set()).add(row["id"])
                rows.append(row)
            _upsert(db, Review, rows, "id")
            n += len(rows)
        if prune:
            item_ids = sorted(loaded)
            for i in range(0, len(item_ids), 500):
                part = item_ids[i : i + 500]
                keep = set().union(*(loaded[item] for item in part))
                existing = db.scalars(select(Review.id).where(Review.item_id.in_(part))).all()
                stale = [rid for rid in existing if rid not in keep]
                for j in range(0, len(stale), 1000):
                    db.execute(delete(Review).where(Review.id.in_(stale[j : j + 1000])))
                pruned += len(stale)
        db.commit()
    return {"reviews": n, "items": len(loaded), "skipped_unknown_item": skipped, "pruned": pruned}
