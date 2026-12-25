"""Overlap between the store catalog and the `also_buy` / `also_view` lists of Amazon Reviews 2018.

Why: Amazon Reviews 2023 ships `bought_together` empty, so the store has no first-party complement
signal. The 2018 release (Ni, Li and McAuley, EMNLP 2019) carries `also_buy` and `also_view` lists
per product. This module measures how much of that signal lands inside the catalog slice.

Facts checked against the live server on 2026-12-25:

- Per-category metadata is served at `{AMAZON_2018_BASE}/metaFiles2/meta_<Category>.json.gz`, one
  JSON object per line, with keys `asin`, `also_buy` (list of ASINs) and `also_view` (list of ASINs).
- The 2023 documentation states that the `asin` of earlier releases is the parent ID, so a 2018
  `asin` is compared with a 2023 `parent_asin`. Measured on Video_Games, that undercounts: many 2018
  records are keyed by an ASIN that the 2023 release lists as a child (`asin`) of a different
  `parent_asin`. When `data/processed/item_asins.parquet` exists (child ASINs per catalog item, a
  by-product of `reco data reviews`), those child ASINs are matched as well.
- The 2018 release has no `Beauty_and_Personal_Care` file; its beauty categories are `All_Beauty`
  and `Luxury_Beauty`.

Nothing raw is stored: each file is decompressed while it downloads and only matching records are
parsed. Outputs go to `data/interim/` (gitignored): `<name>_edges.parquet` holds the in-catalog
edges and `<name>.json` the aggregate counts. The data card reads `overlap2018.json` (the full
measurement) and, if present, `overlap2018_child_probe.json` (a partial run that shows what child
ASINs add).
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import orjson
import polars as pl

from reco import config
from reco.data.download import iter_gzip_lines, remote_size

AMAZON_2018_BASE = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2"
# 2018 category files that can hold items of the eight store departments.
CATEGORIES_2018: tuple[str, ...] = (  # largest first, so the long streams start immediately
    "Home_and_Kitchen",
    "Electronics",
    "Toys_and_Games",
    "Sports_and_Outdoors",
    "Office_Products",
    "Cell_Phones_and_Accessories",
    "Video_Games",
    "All_Beauty",
    "Luxury_Beauty",
)
RELATED_KINDS = ("also_buy", "also_view")
# The 2018 crawl ends in October 2018; items first reviewed later cannot be in it.
CRAWL_END_MS = 1_538_352_000_000  # 2018-10-01 UTC

_ASIN_RE = re.compile(rb'"asin":\s*"([^"]+)"')


def meta_2018_url(category: str) -> str:
    return f"{AMAZON_2018_BASE}/metaFiles2/meta_{category}.json.gz"


def scan_lines(lines: Iterable[bytes], wanted: dict[str, int]) -> Iterator[dict[str, Any]]:
    """Yield one record per 2018 metadata line whose `asin` maps to a catalog item.

    `wanted` maps an ASIN to an `item_idx`: every 2023 `parent_asin`, plus child ASINs when they are
    known. A record lists, for each related kind, the ASINs of the 2018 list and which catalog
    items they resolve to.
    """
    for line in lines:
        m = _ASIN_RE.search(line)
        if not m or m.group(1).decode("ascii", "replace") not in wanted:
            continue
        try:
            obj = orjson.loads(line)
        except orjson.JSONDecodeError:
            continue
        asin = obj.get("asin")
        if not isinstance(asin, str) or asin not in wanted:
            continue
        item_idx = wanted[asin]
        out: dict[str, Any] = {"asin": asin, "item_idx": item_idx}
        for kind in RELATED_KINDS:
            raw = obj.get(kind)
            targets = {t for t in raw if isinstance(t, str) and t != asin} if isinstance(raw, list) else set()
            out[f"{kind}_targets"] = sorted(targets)
            out[f"{kind}_in_catalog"] = sorted({wanted[t] for t in targets if t in wanted} - {item_idx})
        yield out


def summarise(
    records: list[dict[str, Any]],
    n_items: int,
    item_dept: dict[int, str] | None = None,
    item_first_ts: dict[int, int | None] | None = None,
    parent_asins: set[str] | None = None,
) -> tuple[dict[str, Any], list[tuple[int, int, str]]]:
    """Aggregate records into overlap counts and a de-duplicated edge list.

    An item can match several 2018 lines (two category files, or several child ASINs); their lists
    are unioned.
    """
    targets: dict[str, dict[int, set[str]]] = {k: {} for k in RELATED_KINDS}
    inside: dict[str, dict[int, set[int]]] = {k: {} for k in RELATED_KINDS}
    found: set[int] = set()
    via_parent: set[int] = set()
    for r in records:
        idx = r["item_idx"]
        found.add(idx)
        if parent_asins is None or r["asin"] in parent_asins:
            via_parent.add(idx)
        for kind in RELATED_KINDS:
            targets[kind].setdefault(idx, set()).update(r[f"{kind}_targets"])
            inside[kind].setdefault(idx, set()).update(r[f"{kind}_in_catalog"])
    edges: list[tuple[int, int, str]] = []
    stats: dict[str, Any] = {
        "catalog_items": n_items,
        "found_in_2018": len(found),
        "found_share": len(found) / n_items if n_items else 0.0,
        "found_by_parent_asin": len(via_parent),
        "found_only_by_child_asin": len(found - via_parent),
    }
    for kind in RELATED_KINDS:
        with_list = sum(1 for t in targets[kind].values() if t)
        listed = sum(len(t) for t in targets[kind].values())
        hits = sum(len(t) for t in inside[kind].values())
        sources = sum(1 for t in inside[kind].values() if t)
        for idx in sorted(inside[kind]):
            edges.extend((idx, t, kind) for t in sorted(inside[kind][idx]))
        stats[kind] = {
            "items_with_list": with_list,
            "share_of_found": with_list / len(found) if found else 0.0,
            "share_of_catalog": with_list / n_items if n_items else 0.0,
            "targets_listed": listed,
            "targets_in_catalog": hits,
            "target_share_in_catalog": hits / listed if listed else 0.0,
            "items_with_in_catalog_target": sources,
            "share_of_catalog_with_in_catalog_target": sources / n_items if n_items else 0.0,
        }
    if item_dept:
        per: dict[str, Counter[str]] = {}
        for idx, dept in item_dept.items():
            c = per.setdefault(dept, Counter())
            c["items"] += 1
            if idx in found:
                c["found"] += 1
                c["with_also_buy"] += int(bool(targets["also_buy"].get(idx)))
                c["with_also_buy_in_catalog"] += int(bool(inside["also_buy"].get(idx)))
                c["with_also_view_in_catalog"] += int(bool(inside["also_view"].get(idx)))
        stats["per_department"] = [
            {
                "dept": dept,
                "items": c["items"],
                "found": c["found"],
                "with_also_buy": c["with_also_buy"],
                "with_also_buy_in_catalog": c["with_also_buy_in_catalog"],
                "with_also_view_in_catalog": c["with_also_view_in_catalog"],
            }
            for dept, c in sorted(per.items())
        ]
    if item_first_ts:
        old = {i for i, ts in item_first_ts.items() if ts is not None and ts < CRAWL_END_MS}
        stats["items_first_reviewed_before_2018_10"] = len(old)
        stats["found_among_those"] = len(old & found)
    return stats, edges


def _scan_category(category: str, wanted: dict[str, int], max_lines: int | None = None) -> dict[str, Any]:
    url = meta_2018_url(category)
    t0 = time.time()
    records: list[dict[str, Any]] = []
    scanned = 0

    def counted() -> Iterator[bytes]:
        nonlocal scanned
        for line in iter_gzip_lines(url):
            scanned += 1
            yield line
            if max_lines is not None and scanned >= max_lines:
                return

    records.extend(scan_lines(counted(), wanted))
    return {
        "category": category,
        "url": url,
        "source_bytes": remote_size(url),
        "lines_scanned": scanned,
        "matched": len(records),
        "seconds": round(time.time() - t0, 1),
        "complete": max_lines is None,
        "records": records,
    }


def _universe_overlap(targets: set[str]) -> dict[str, int] | None:
    """How many 2018 `also_buy` targets exist as item IDs in the local 2023 5-core rating files."""
    from reco.data import amazon
    from reco.data.sources import DEPARTMENTS

    if not targets or not all(amazon.ratings_path(d).is_file() for d in DEPARTMENTS):
        return None
    import duckdb

    con = duckdb.connect()
    con.execute("SET memory_limit='2GB'")
    con.execute("SET threads=4")
    tmp = config.INTERIM / "duckdb_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory='{tmp.as_posix()}'")
    con.register("targets_py", pl.DataFrame({"asin": sorted(targets)}).to_arrow())
    con.execute("CREATE TABLE targets AS SELECT asin FROM targets_py")
    union = " UNION ALL ".join(f"SELECT parent_asin FROM {amazon._ratings_sql(d)}" for d in DEPARTMENTS)
    hit = con.execute(
        f"SELECT count(*) FROM targets WHERE asin IN (SELECT DISTINCT parent_asin FROM ({union}))"
    ).fetchone()[0]
    con.close()
    return {"distinct_targets": len(targets), "present_in_2023_5core": int(hit)}


def run(
    root: Path | None = None,
    categories: Iterable[str] = CATEGORIES_2018,
    workers: int = 3,
    max_lines: int | None = None,
    universe: bool = True,
    out_dir: Path | None = None,
    use_children: bool = True,
    name: str = "overlap2018",
) -> dict[str, Any]:
    """Stream the 2018 metadata files and write the overlap statistics and the in-catalog edges."""
    root = Path(root or config.PROCESSED)
    out_dir = Path(out_dir or config.INTERIM)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = pl.read_parquet(root / "items.parquet", columns=["item_idx", "parent_asin", "dept", "first_ts"])
    parents = dict(zip(items["parent_asin"].to_list(), items["item_idx"].to_list(), strict=True))
    wanted = dict(parents)
    child_path = root / "item_asins.parquet"  # written by `reco data reviews`; absent until that has run
    n_children = 0
    if use_children and child_path.is_file():
        for idx, asin in pl.read_parquet(child_path).select("item_idx", "asin").iter_rows():
            if asin not in wanted:
                wanted[asin] = idx
                n_children += 1
    cats = list(categories)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        scans = list(pool.map(lambda c: _scan_category(c, wanted, max_lines), cats))
    records = [r for s in scans for r in s.pop("records")]
    stats, edges = summarise(
        records,
        n_items=items.height,
        item_dept=dict(zip(items["item_idx"].to_list(), items["dept"].to_list(), strict=True)),
        item_first_ts=dict(zip(items["item_idx"].to_list(), items["first_ts"].to_list(), strict=True)),
        parent_asins=set(parents),
    )
    stats["child_asins_known"] = n_children
    stats["items_with_known_child_asins"] = (
        int(pl.read_parquet(child_path)["item_idx"].n_unique()) if n_children else 0
    )
    stats["categories"] = cats
    stats["sources"] = scans
    stats["complete"] = all(s["complete"] for s in scans) and set(cats) == set(CATEGORIES_2018)
    stats["measured_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    if universe:
        targets = {t for r in records for t in r["also_buy_targets"]}
        stats["also_buy_targets_vs_2023_5core"] = _universe_overlap(targets)
    edge_df = pl.DataFrame(
        {
            "src_item_idx": [e[0] for e in edges],
            "dst_item_idx": [e[1] for e in edges],
            "kind": [e[2] for e in edges],
        },
        schema={"src_item_idx": pl.Int32, "dst_item_idx": pl.Int32, "kind": pl.String},
    ).unique(maintain_order=True)
    edge_df.write_parquet(out_dir / f"{name}_edges.parquet", compression="zstd")
    stats["edges_written"] = edge_df.height
    (out_dir / f"{name}.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats
