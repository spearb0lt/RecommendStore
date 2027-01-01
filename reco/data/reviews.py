"""Review text for the catalog items, extracted from Amazon Reviews 2023 without storing raw files.

The per-department review files are 0.8 to 8.3 GB each (27.3 GB for the eight departments), so they
are decompressed while they download and only the reviews of the 48,000 kept items are parsed.

Selection, per item:
  - a review needs a rating from 1 to 5, a timestamp, a reviewer ID and at least `min_chars` of text
  - HTML character references in text and titles are decoded (`&#34;` is a quotation mark in the
    source files), then text is whitespace-normalised and cut at `max_chars` on a word boundary;
    titles at 200 characters
  - exact repeats (same reviewer, item and timestamp) are dropped
  - the `per_item` best reviews are kept, ranked by helpful votes, then by recency

Output `data/processed/reviews.parquet` (see `reco.data.schemas.reviews_schema`):

    review_id      Int64    item_idx * 1000 + rank; stable key used for the database upsert
    item_idx       Int32    catalog item
    parent_asin    String
    rank           Int16    0 = most helpful
    user_id        String   reviewer ID as published in the dataset
    rating         Float32
    title, text    String
    ts             Int64    review time, milliseconds UTC
    verified       Boolean  verified-purchase flag
    helpful_votes  Int32

Reviews are display content. Anything that uses them as model features must filter on `ts` with the
same global cut-off as the interaction log (PLAN.md section 6.5).

A full run is hours of download and belongs in Colab (`notebooks/02_review_text.ipynb`). Locally,
`max_bytes` bounds how much of a file is read, which is how this module is tested against the
real source.
"""

from __future__ import annotations

import hashlib
import heapq
import html
import json
import re
import time
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import orjson
import polars as pl

from reco import config
from reco.data.download import iter_gzip_lines, remote_size
from reco.data.sources import DEPARTMENTS, DEPT_BY_SLUG, Department, reviews_url

PARTS_DIR = config.INTERIM / "reviews"
ID_STRIDE = 1000  # review_id = item_idx * ID_STRIDE + rank, so per_item must stay below it
TITLE_MAX = 200
SCHEMA = {
    "review_id": pl.Int64,
    "item_idx": pl.Int32,
    "parent_asin": pl.String,
    "rank": pl.Int16,
    "user_id": pl.String,
    "rating": pl.Float32,
    "title": pl.String,
    "text": pl.String,
    "ts": pl.Int64,
    "verified": pl.Boolean,
    "helpful_votes": pl.Int32,
}

_PARENT_RE = re.compile(rb'"parent_asin":\s*"([^"]+)"')


def normalise_text(value: Any) -> str:
    """Decode HTML character references, turn line-break tags into spaces and collapse whitespace.

    The source files carry references such as `&#34;` and `&amp;` in about one review in twenty;
    shown as they are, a reader sees the code, not the character. Decoding runs until the text stops
    changing (a few texts are escaped two to four times), so applying this function again changes
    nothing.
    """
    if not isinstance(value, str):
        return ""
    text = value
    for _ in range(8):
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    return " ".join(text.replace("<br />", " ").replace("<br/>", " ").replace("<br>", " ").split())


def clean_text(value: Any, limit: int) -> str:
    """`normalise_text`, then cut at `limit` characters, on a word boundary when one is near."""
    text = normalise_text(value)
    if len(text) <= limit:
        return text
    cut = text[:limit]
    space = cut.rfind(" ")
    if space >= limit * 0.8:
        cut = cut[:space]
    return cut.rstrip(" ,;:") + "..."


def select_reviews(
    lines: Iterable[bytes],
    wanted: dict[str, int],
    per_item: int = 20,
    min_chars: int = 20,
    max_chars: int = 2000,
) -> tuple[list[dict[str, Any]], dict[str, int], dict[int, set[str]]]:
    """Pick the best `per_item` reviews for each wanted item from a stream of JSON lines.

    `wanted` maps `parent_asin` to `item_idx`. Returns (rows sorted by item and rank, counters,
    child ASINs seen per item). The child ASINs are the variant IDs under a parent; earlier Amazon
    releases key some products by them, so they are kept as a by-product for ID matching.
    Memory is bounded by `len(wanted) * per_item` reviews.
    """
    if not 1 <= per_item < ID_STRIDE:
        raise ValueError(f"per_item must be between 1 and {ID_STRIDE - 1}")
    heaps: dict[int, list[tuple[int, int, int, dict[str, Any]]]] = {}
    seen: set[tuple[int, str, int]] = set()
    stats: Counter[str] = Counter()
    wanted_bytes = {k.encode() for k in wanted}
    children: dict[int, set[str]] = {}
    serial = 0
    for line in lines:
        stats["lines"] += 1
        m = _PARENT_RE.search(line)
        if not m or m.group(1) not in wanted_bytes:
            continue
        try:
            obj = orjson.loads(line)
        except orjson.JSONDecodeError:
            stats["bad_json"] += 1
            continue
        asin = obj.get("parent_asin")
        if not isinstance(asin, str) or asin not in wanted:
            continue
        stats["matched"] += 1
        child = obj.get("asin")
        if isinstance(child, str) and child:
            children.setdefault(wanted[asin], set()).add(child)
        rating, ts, user = obj.get("rating"), obj.get("timestamp"), obj.get("user_id")
        if (
            not isinstance(rating, int | float)
            or not 1 <= rating <= 5
            or not isinstance(ts, int)
            or not isinstance(user, str)
            or not user
        ):
            stats["dropped_invalid"] += 1
            continue
        text = clean_text(obj.get("text"), max_chars)
        if len(text) < min_chars:
            stats["dropped_short"] += 1
            continue
        item_idx = wanted[asin]
        key = (item_idx, user, ts)
        if key in seen:
            stats["dropped_repeat"] += 1
            continue
        seen.add(key)
        votes = obj.get("helpful_vote")
        votes = int(votes) if isinstance(votes, int | float) and votes > 0 else 0
        row = {
            "item_idx": item_idx,
            "parent_asin": asin,
            "user_id": user[:64],
            "rating": float(rating),
            "title": clean_text(obj.get("title"), TITLE_MAX),
            "text": text,
            "ts": ts,
            "verified": bool(obj.get("verified_purchase")),
            "helpful_votes": votes,
        }
        serial += 1
        entry = (votes, ts, serial, row)  # min-heap: the weakest kept review sits on top
        heap = heaps.setdefault(item_idx, [])
        if len(heap) < per_item:
            heapq.heappush(heap, entry)
        else:
            stats["over_the_cap"] += 1  # one review loses its place: the new one or the weakest kept
            if entry[:2] > heap[0][:2]:
                heapq.heapreplace(heap, entry)
    rows: list[dict[str, Any]] = []
    for item_idx in sorted(heaps):
        ranked = sorted(heaps[item_idx], key=lambda e: (-e[0], -e[1], e[2]))
        for rank, (_, _, _, row) in enumerate(ranked):
            rows.append({"review_id": item_idx * ID_STRIDE + rank, "rank": rank, **row})
    stats["kept"] = len(rows)
    stats["items_with_reviews"] = len(heaps)
    return rows, dict(stats), children


def to_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=SCHEMA, orient="row") if rows else pl.DataFrame(schema=SCHEMA)


def _wanted(root: Path, dept: str | None = None) -> dict[str, int]:
    items = pl.scan_parquet(root / "items.parquet").select("item_idx", "parent_asin", "dept")
    if dept is not None:
        items = items.filter(pl.col("dept") == dept)
    df = items.collect()
    return dict(zip(df["parent_asin"].to_list(), df["item_idx"].to_list(), strict=True))


def answers(saved: dict[str, Any], params: dict[str, int], max_bytes: int | None) -> bool:
    """Whether a saved part can stand in for a new read: same selection, and read at least as far.

    A part cut short by `max_bytes` must not be taken for the whole file by a later unbounded run.
    """
    if saved.get("params") != params:
        return False
    if saved.get("complete"):
        return True
    return max_bytes is not None and int(saved.get("bytes_read") or 0) >= max_bytes


def extract_department(
    dept: Department,
    root: Path | None = None,
    per_item: int = 20,
    min_chars: int = 20,
    max_chars: int = 2000,
    max_bytes: int | None = None,
    force: bool = False,
    parts_dir: Path | None = None,
) -> dict[str, Any]:
    """Stream one department's review file and write `<parts_dir>/<slug>.parquet` plus its statistics."""
    root = Path(root or config.PROCESSED)
    parts_dir = Path(parts_dir or PARTS_DIR)
    parts_dir.mkdir(parents=True, exist_ok=True)
    out_path, stats_path = parts_dir / f"{dept.slug}.parquet", parts_dir / f"{dept.slug}.stats.json"
    params = {"per_item": per_item, "min_chars": min_chars, "max_chars": max_chars}
    if out_path.is_file() and stats_path.is_file() and not force:
        saved = json.loads(stats_path.read_text(encoding="utf-8"))
        if answers(saved, params, max_bytes):
            return saved
    wanted = _wanted(root, dept.slug)
    url = reviews_url(dept.amazon_category)
    total = remote_size(url)
    read = 0
    t0 = time.time()

    def progress(n: int) -> None:
        nonlocal read
        read += n

    def bounded() -> Iterable[bytes]:
        for line in iter_gzip_lines(url, on_progress=progress):
            yield line
            if max_bytes is not None and read >= max_bytes:
                return

    rows, counters, children = select_reviews(
        bounded(), wanted, per_item=per_item, min_chars=min_chars, max_chars=max_chars
    )
    to_frame(rows).write_parquet(out_path, compression="zstd")
    pairs = sorted((idx, asin) for idx, asins in children.items() for asin in asins)
    pl.DataFrame(
        {"item_idx": [i for i, _ in pairs], "asin": [a for _, a in pairs]},
        schema={"item_idx": pl.Int32, "asin": pl.String},
    ).write_parquet(parts_dir / f"{dept.slug}.asins.parquet", compression="zstd")
    stats = {
        "dept": dept.slug,
        "source_url": url,
        "source_bytes": total,
        "bytes_read": read,
        "complete": max_bytes is None or (total is not None and read >= total),
        "items_wanted": len(wanted),
        "params": params,
        **counters,
        "seconds": round(time.time() - t0, 1),
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


RECLEAN_FILE = "_reclean.json"


def reclean_parts(root: Path | None = None, parts_dir: Path | None = None) -> dict[str, Any]:
    """Apply `normalise_text` to the text and titles of the saved parts, then merge again.

    For parts extracted before a change of the text rules: it brings their text to what the current
    rules produce without reading 27 GB again. Rows are neither added nor dropped, so a review whose
    text is shorter than `min_chars` once decoded stays (a fresh extraction would have passed it
    over for the next review of that item); the count is reported as `below_min_chars`.
    """
    parts_dir = Path(parts_dir or PARTS_DIR)
    counts = {"parts": 0, "rows": 0, "text_changed": 0, "title_changed": 0, "below_min_chars": 0}
    for dept in DEPARTMENTS:
        path = parts_dir / f"{dept.slug}.parquet"
        stats_path = parts_dir / f"{dept.slug}.stats.json"
        if not path.is_file():
            continue
        frame = pl.read_parquet(path)
        cleaned = frame.with_columns(
            pl.col("text").map_elements(normalise_text, return_dtype=pl.String),
            pl.col("title").map_elements(normalise_text, return_dtype=pl.String),
        )
        min_chars = 0
        if stats_path.is_file():
            min_chars = int(json.loads(stats_path.read_text(encoding="utf-8"))["params"]["min_chars"])
        counts["parts"] += 1
        counts["rows"] += frame.height
        counts["text_changed"] += int((frame["text"] != cleaned["text"]).sum())
        counts["title_changed"] += int((frame["title"] != cleaned["title"]).sum())
        counts["below_min_chars"] += int((cleaned["text"].str.len_chars() < min_chars).sum())
        cleaned.write_parquet(path, compression="zstd")
    if not counts["parts"]:
        raise FileNotFoundError(f"no review parts under {parts_dir}; run `reco data reviews` first")
    record_path = parts_dir / RECLEAN_FILE
    history = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else []
    history.append({**counts, "at": datetime.now(UTC).isoformat(timespec="seconds")})
    record_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    manifest = merge_parts(root=root, parts_dir=parts_dir)
    return {**manifest, "recleaned": counts}


def merge_parts(root: Path | None = None, parts_dir: Path | None = None) -> dict[str, Any]:
    """Combine the per-department parts into `reviews.parquet`, validate it and write its manifest."""
    from reco.data.schemas import ValidationReport, reviews_schema, run_schema

    root = Path(root or config.PROCESSED)
    parts_dir = Path(parts_dir or PARTS_DIR)
    parts = [
        parts_dir / f"{d.slug}.parquet" for d in DEPARTMENTS if (parts_dir / f"{d.slug}.parquet").is_file()
    ]
    if not parts:
        raise FileNotFoundError(f"no review parts under {parts_dir}; run `reco data reviews` first")
    frame = pl.concat([pl.read_parquet(p) for p in parts]).sort("review_id")
    report = ValidationReport(root=str(root))
    run_schema(report, "reviews", reviews_schema(), frame)
    known = pl.scan_parquet(root / "items.parquet").select("item_idx", "parent_asin").collect()
    orphans = frame.join(known, on=["item_idx", "parent_asin"], how="anti").height
    report.add("reviews", "item_idx and parent_asin exist in items", orphans)
    if not report.ok:
        failed = "; ".join(f"{r.check} ({r.failures})" for r in report.failed)
        raise ValueError(f"reviews failed validation: {failed}")
    out = root / "reviews.parquet"
    frame.write_parquet(out, compression="zstd")
    asin_parts = [parts_dir / f"{d.slug}.asins.parquet" for d in DEPARTMENTS]
    asin_parts = [a for a in asin_parts if a.is_file()]
    if asin_parts:
        pl.concat([pl.read_parquet(a) for a in asin_parts]).unique().sort("item_idx", "asin").write_parquet(
            root / "item_asins.parquet", compression="zstd"
        )
    sources = [
        json.loads((parts_dir / f"{d.slug}.stats.json").read_text(encoding="utf-8"))
        for d in DEPARTMENTS
        if (parts_dir / f"{d.slug}.stats.json").is_file()
    ]
    manifest = {
        "file": "reviews.parquet",
        "bytes": out.stat().st_size,
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "rows": frame.height,
        "items_with_reviews": frame["item_idx"].n_unique(),
        "departments": [s["dept"] for s in sources],
        "complete": len(sources) == len(DEPARTMENTS) and all(s.get("complete") for s in sources),
        "sources": sources,
        "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    reclean = parts_dir / RECLEAN_FILE
    if reclean.is_file():  # the parts were brought to newer text rules after they were extracted
        manifest["recleaned"] = json.loads(reclean.read_text(encoding="utf-8"))
    (root / "reviews.manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run(
    depts: Iterable[str] | None = None,
    per_item: int = 20,
    min_chars: int = 20,
    max_chars: int = 2000,
    max_bytes: int | None = None,
    force: bool = False,
    root: Path | None = None,
    parts_dir: Path | None = None,
) -> dict[str, Any]:
    """Extract the given departments (all by default), smallest file first, then merge."""
    chosen = [DEPT_BY_SLUG[s] for s in depts] if depts else list(DEPARTMENTS)
    chosen.sort(key=lambda d: remote_size(reviews_url(d.amazon_category)) or 0)
    for dept in chosen:
        stats = extract_department(
            dept,
            root=root,
            per_item=per_item,
            min_chars=min_chars,
            max_chars=max_chars,
            max_bytes=max_bytes,
            force=force,
            parts_dir=parts_dir,
        )
        print(
            f"reviews {dept.slug}: kept {stats.get('kept', 0):,} for {stats.get('items_with_reviews', 0):,} items "
            f"from {stats['bytes_read'] / 1e6:,.0f} MB" + ("" if stats["complete"] else " (partial)"),
            flush=True,
        )
    return merge_parts(root=root, parts_dir=parts_dir)
