"""Load the processed catalog (items and categories) into the database. Safe to run again: rows are
upserted, so carts and orders that reference items stay valid."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
from sqlalchemy.orm import Session, sessionmaker

from reco import config
from recoapi.models import Category, Item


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
