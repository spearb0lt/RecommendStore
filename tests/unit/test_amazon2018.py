"""Overlap of the catalog with the 2018 `also_buy` / `also_view` lists, on synthetic metadata lines."""

from __future__ import annotations

import orjson

from reco.data import amazon2018


def _meta(asin, also_buy=(), also_view=(), **extra) -> bytes:
    return orjson.dumps(
        {"asin": asin, "title": "t", "also_buy": list(also_buy), "also_view": list(also_view), **extra}
    )


WANTED = {"P0": 0, "P1": 1, "P2": 2, "P3": 3, "C2a": 2, "C2b": 2}  # C2a and C2b are child ASINs of item 2
PARENTS = {"P0", "P1", "P2", "P3"}


def test_scan_keeps_catalog_items_and_resolves_targets():
    lines = [
        _meta("P0", also_buy=["P1", "ZZ", "P1", "P0", "C2a"], also_view=["P3"]),
        _meta("ZZ", also_buy=["P0"]),  # not a catalog item
        orjson.dumps({"asin": "P1", "also_buy": "not-a-list", "also_view": None}),
        b"{broken",
        orjson.dumps({"title": 'mentions "asin": "P0" only in text', "asin": "QQ"}),
    ]
    records = list(amazon2018.scan_lines(lines, WANTED))
    assert [r["asin"] for r in records] == ["P0", "P1"]
    p0 = records[0]
    assert p0["also_buy_targets"] == ["C2a", "P1", "ZZ"]  # de-duplicated, without the item itself
    assert p0["also_buy_in_catalog"] == [1, 2] and p0["also_view_in_catalog"] == [3]
    assert records[1]["also_buy_targets"] == [] and records[1]["also_buy_in_catalog"] == []


def test_summary_unions_records_and_counts_child_matches():
    lines = [
        _meta("P0", also_buy=["P1", "ZZ"], also_view=["P3"]),
        _meta("P0", also_buy=["P2", "P1"]),  # the same item again, from another category file
        _meta("C2a", also_buy=["P0", "C2b", "YY"]),  # item 2, found only through a child ASIN
        _meta("C2b", also_buy=["P3"]),
        _meta("P1"),  # found, with empty lists
    ]
    records = list(amazon2018.scan_lines(lines, WANTED))
    stats, edges = amazon2018.summarise(
        records,
        n_items=4,
        item_dept={0: "games", 1: "games", 2: "toys", 3: "toys"},
        item_first_ts={0: 1_400_000_000_000, 1: 1_600_000_000_000, 2: 1_400_000_000_000, 3: None},
        parent_asins=PARENTS,
    )
    assert stats["found_in_2018"] == 3 and stats["found_share"] == 0.75
    assert stats["found_by_parent_asin"] == 2 and stats["found_only_by_child_asin"] == 1
    buy = stats["also_buy"]
    assert buy["items_with_list"] == 2  # items 0 and 2; item 1 has an empty list
    assert buy["targets_listed"] == 3 + 4  # item 0: P1, ZZ, P2; item 2: P0, C2b, YY, P3
    assert (
        buy["targets_in_catalog"] == 2 + 2
    )  # item 0 -> 1, 2; item 2 -> 0, 3 (its own child is not a neighbour)
    assert buy["items_with_in_catalog_target"] == 2 and buy["share_of_catalog_with_in_catalog_target"] == 0.5
    assert stats["also_view"]["targets_in_catalog"] == 1
    assert sorted(e for e in edges if e[2] == "also_buy") == [
        (0, 1, "also_buy"),
        (0, 2, "also_buy"),
        (2, 0, "also_buy"),
        (2, 3, "also_buy"),
    ]
    assert (0, 3, "also_view") in edges and len(edges) == len(set(edges))
    per = {d["dept"]: d for d in stats["per_department"]}
    assert per["games"] == {
        "dept": "games",
        "items": 2,
        "found": 2,
        "with_also_buy": 1,
        "with_also_buy_in_catalog": 1,
        "with_also_view_in_catalog": 1,
    }
    assert per["toys"]["found"] == 1 and per["toys"]["with_also_buy_in_catalog"] == 1
    assert stats["items_first_reviewed_before_2018_10"] == 2 and stats["found_among_those"] == 2


def test_summary_of_nothing():
    stats, edges = amazon2018.summarise([], n_items=0)
    assert stats["found_in_2018"] == 0 and stats["found_share"] == 0.0 and edges == []
    assert stats["also_buy"]["target_share_in_catalog"] == 0.0


def test_urls_cover_the_departments():
    assert amazon2018.meta_2018_url("Video_Games").endswith("/amazon_v2/metaFiles2/meta_Video_Games.json.gz")
    assert len(amazon2018.CATEGORIES_2018) == 9 and "Luxury_Beauty" in amazon2018.CATEGORIES_2018
