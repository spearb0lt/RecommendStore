"""Benchmark loaders on synthetic raw files written in the documented source formats."""

from __future__ import annotations

import gzip
import json
import zipfile

import polars as pl
import pytest

from reco import config
from reco.data import benchmarks as bench
from reco.data.benchmarks import rees46, retailrocket

DAY = 86_400_000
MIN = 60_000
T0 = 1_433_203_200_000  # 2015-06-02 00:00:00 UTC


@pytest.fixture(autouse=True)
def _scratch(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INTERIM", tmp_path / "interim")


# --------------------------------------------------------------------------------------
# RetailRocket
# --------------------------------------------------------------------------------------


def _retailrocket_zip(path):
    events = [
        "timestamp,visitorid,event,itemid,transactionid",
        f"{T0},1,view,100,",
        f"{T0 + 5 * MIN},1,addtocart,100,",
        f"{T0 + 10 * MIN},1,transaction,100,7001",
        f"{T0 + 10 * MIN},1,transaction,100,7001",  # an exact duplicate row
        f"{T0 + 50 * MIN},1,view,200,",  # more than 30 minutes later: a new session
        f"{T0 + 2 * DAY},2,view,200,",
        f"{T0 + 2 * DAY + MIN},2,view,300,",
        f"{T0 + 9 * DAY},3,view,100,",
        f"{T0 + 10 * DAY},3,view,999,",  # an item with no properties at all
        f"{T0 + 10 * DAY + MIN},3,addtocart,999,",
    ]
    part1 = [
        "timestamp,itemid,property,value",
        f"{T0 - DAY},100,categoryid,10",
        f"{T0 + 5 * DAY},100,categoryid,11",  # item 100 changes category on day 5
        f"{T0 - DAY},100,888,n12.000 55123",
        f"{T0 - DAY},100,available,1",
    ]
    part2 = [
        "timestamp,itemid,property,value",
        f"{T0 + 3 * DAY},200,categoryid,20",  # first snapshot is after item 200's first events
        f"{T0 - DAY},300,categoryid,30",
    ]
    tree = ["categoryid,parentid", "10,1", "11,1", "20,2", "30,2", "1,", "2,"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("events.csv", "\n".join(events) + "\n")
        zf.writestr("item_properties_part1.csv", "\n".join(part1) + "\n")
        zf.writestr("item_properties_part2.csv", "\n".join(part2) + "\n")
        zf.writestr("category_tree.csv", "\n".join(tree) + "\n")
    return path


@pytest.fixture()
def rr(tmp_path):
    archive = _retailrocket_zip(tmp_path / "raw" / "archive.zip")
    raw = retailrocket.extract(archive)
    manifest = retailrocket.build(raw, tmp_path / "out", source={"archive_bytes": archive.stat().st_size})
    return manifest, pl.read_parquet(tmp_path / "out" / "events.parquet"), tmp_path


def test_retailrocket_extract_keeps_only_category_rows(rr):
    _, _, tmp = rr
    raw = tmp / "raw"
    assert {p.name for p in raw.iterdir()} == {
        "archive.zip",
        "events.csv",
        "category_tree.csv",
        "item_category.csv",
    }
    rows = (raw / "item_category.csv").read_text().strip().splitlines()
    assert rows[0] == "timestamp,itemid,categoryid" and len(rows) == 1 + 4


def test_retailrocket_events_in_common_schema(rr):
    manifest, ev, _ = rr
    bench.events_schema().validate(ev, lazy=True)
    assert list(ev.schema.items()) == list(bench.EVENT_SCHEMA.items())
    assert manifest["steps"] == {
        "raw_rows": 10,
        "rows_with_unknown_event": 0,
        "rows_in": 10,
        "exact_duplicates_dropped": 1,
        "rows": 9,
    }
    assert ev["event"].value_counts().sort("event").to_dicts() == [
        {"event": "cart", "count": 2},
        {"event": "purchase", "count": 1},
        {"event": "view", "count": 6},
    ]
    assert ev["ts"].is_sorted()
    assert ev["price"].null_count() == ev.height and ev["brand"].null_count() == ev.height
    purchase = ev.filter(pl.col("event") == "purchase").row(0, named=True)
    assert purchase["transaction_id"] == 7001 and purchase["user_id"] == 1 and purchase["item_id"] == 100
    assert manifest["raw_counts"] == {"events": 10, "view": 6, "cart": 2, "purchase": 2, "users": 3}
    assert manifest["raw_counts_match_published"] is False  # it is a toy file
    assert manifest["licence"] == "CC BY-NC-SA 4.0"


def test_retailrocket_sessions_follow_the_inactivity_gap(rr):
    _, ev, _ = rr
    u1 = ev.filter(pl.col("user_id") == 1).sort("ts")
    sessions = u1["session_id"].to_list()
    assert (
        sessions[0] == sessions[1] == sessions[2] != sessions[3]
    )  # the 40-minute pause starts a new session
    assert ev["session_id"].n_unique() == 5  # user 1: two, user 2: one, user 3: two (a day apart)
    assert sorted(ev["session_id"].unique().to_list()) == list(range(5))
    per_session = ev.group_by("session_id").agg(pl.col("user_id").n_unique().alias("users"))
    assert per_session["users"].max() == 1


def test_retailrocket_category_is_as_of_the_event_time(rr):
    _, ev, _ = rr
    cat = {(r["user_id"], r["item_id"], r["event"]): r["category_id"] for r in ev.iter_rows(named=True)}
    assert cat[(1, 100, "view")] == 10  # before the change on day 5
    assert cat[(3, 100, "view")] == 11  # after it
    assert cat[(1, 200, "view")] == 20  # event precedes the first snapshot: first known category
    assert cat[(2, 300, "view")] == 30
    assert cat[(3, 999, "view")] is None  # no properties at all


def test_retailrocket_split_manifest_and_categories(rr):
    manifest, ev, tmp = rr
    split = manifest["split"]
    assert (
        split["t_val_ms"] % DAY == 0
        and split["t_test_ms"] % DAY == 0
        and split["t_val_ms"] <= split["t_test_ms"]
    )
    expected = (
        pl.when(pl.col("ts") < split["t_val_ms"])
        .then(0)
        .when(pl.col("ts") < split["t_test_ms"])
        .then(1)
        .otherwise(2)
    )
    assert ev.filter(pl.col("split") != expected).height == 0
    assert ev["split"].is_sorted()
    cats = pl.read_parquet(tmp / "out" / "categories.parquet")
    assert cats.height == 6 and cats.filter(pl.col("parent_id").is_null()).height == 2
    stats = manifest["stats"]
    assert stats["events"] == 9 and stats["users"] == 3 and stats["items"] == 4 and stats["sessions"] == 5
    assert stats["sessions_with_cart"] == 2 and stats["sessions_with_purchase"] == 1
    assert stats["share_with_category"] == pytest.approx(7 / 9)
    on_disk = json.loads((tmp / "out" / "manifest.json").read_text())
    assert on_disk["events_file"]["sha256"] == bench.sha256_file(tmp / "out" / "events.parquet")
    assert on_disk["rules"]["session_gap_minutes"] == 30
    assert bench.load_events("out", root=tmp).collect().height == 9
    assert bench.load_manifest("out", root=tmp)["name"] == "retailrocket"


def test_retailrocket_rejects_an_unexpected_property_header(tmp_path):
    path = tmp_path / "archive.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("events.csv", "timestamp,visitorid,event,itemid,transactionid\n")
        zf.writestr("category_tree.csv", "categoryid,parentid\n")
        zf.writestr("item_properties_part1.csv", "ts,item,prop,val\n1,2,categoryid,3\n")
    with pytest.raises(ValueError, match="unexpected header"):
        retailrocket.extract(path, tmp_path / "raw")


def test_missing_inputs_give_clear_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="extract"):
        retailrocket.build(tmp_path / "nowhere", tmp_path / "out")
    with pytest.raises(FileNotFoundError):
        rees46.build(tmp_path / "missing.csv", out_dir=tmp_path / "out")
    with pytest.raises(FileNotFoundError, match="docs/data-cards"):
        bench.load_events("retailrocket", root=tmp_path)


# --------------------------------------------------------------------------------------
# REES46
# --------------------------------------------------------------------------------------

HEADER = "event_time,event_type,product_id,category_id,category_code,brand,price,user_id,user_session"


def _rees_rows(n_users: int = 300) -> list[str]:
    rows = [HEADER]
    for u in range(n_users):
        uid = 512_000_000 + u * 7919
        day = 1 + u % 28
        session = f"aaaaaaaa-0000-4000-8000-{u:012d}"
        cat = 2053013555631882655 + u % 5
        code = "electronics.smartphone" if u % 3 else ""
        brand = "samsung" if u % 4 else ""
        base = f"2019-10-{day:02d} {u % 24:02d}:15:{u % 60:02d} UTC"
        rows.append(f"{base},view,{1000 + u % 50},{cat},{code},{brand},{100 + u % 7}.50,{uid},{session}")
        if u % 5 == 0:
            later = f"2019-10-{day:02d} {u % 24:02d}:20:{u % 60:02d} UTC"
            rows.append(f"{later},cart,{1000 + u % 50},{cat},{code},{brand},{100 + u % 7}.50,{uid},{session}")
        if u % 10 == 0:
            later = f"2019-10-{day:02d} {u % 24:02d}:25:{u % 60:02d} UTC"
            rows.append(
                f"{later},purchase,{1000 + u % 50},{cat},{code},{brand},{100 + u % 7}.50,{uid},{session}"
            )
        if u % 50 == 0:
            later = f"2019-10-{day:02d} {u % 24:02d}:22:{u % 60:02d} UTC"
            rows.append(
                f"{later},remove_from_cart,{1000 + u % 50},{cat},{code},{brand},{100 + u % 7}.50,{uid},{session}"
            )
    # rows the loader must drop: no session, an unknown event type, and an exact duplicate
    rows.append(f"2019-10-05 10:00:00 UTC,view,1001,2053013555631882655,,,5.00,{512_000_000},")
    rows.append(f"2019-10-05 10:00:01 UTC,wishlist,1001,2053013555631882655,,,5.00,{512_000_000},zz")
    rows.append(rows[1])
    return rows


def test_rees46_full_file(tmp_path):
    csv = tmp_path / "2019-Oct.csv"
    rows = _rees_rows()
    csv.write_text("\n".join(rows) + "\n")
    manifest = rees46.build(csv, out_dir=tmp_path / "out")
    ev = pl.read_parquet(tmp_path / "out" / "events.parquet")
    bench.events_schema().validate(ev, lazy=True)
    assert list(ev.schema.items()) == list(bench.EVENT_SCHEMA.items())
    steps = manifest["steps"]
    assert steps["raw_rows"] == len(rows) - 1
    assert steps["rows_without_session"] == 1 and steps["rows_with_unknown_event"] == 1
    assert steps["exact_duplicates_dropped"] == 1
    assert steps["rows"] == len(rows) - 1 - 3 == ev.height
    assert manifest["stats"]["by_event"] == {"view": 300, "cart": 60, "remove_from_cart": 6, "purchase": 30}
    assert manifest["stats"]["users"] == 300 and manifest["stats"]["sessions"] == 300
    assert manifest["stats"]["sessions_with_cart"] == 60 and manifest["stats"]["sessions_with_purchase"] == 30

    first = ev.filter((pl.col("user_id") == 512_000_000) & (pl.col("event") == "view")).row(0, named=True)
    assert first["ts"] == 1_569_888_900_000  # 2019-10-01 00:15:00 UTC
    assert first["item_id"] == 1000 and first["category_id"] == 2053013555631882655
    assert first["price"] == pytest.approx(100.5) and first["transaction_id"] is None
    assert first["brand"] is None and first["category_code"] is None  # empty strings become null
    assert ev["brand"].drop_nulls().unique().to_list() == ["samsung"]
    assert ev["ts"].is_sorted() and ev["split"].is_sorted()
    assert set(ev["split"].unique().to_list()) == {0, 1, 2}
    # one session id per source session, never shared between users
    assert ev.group_by("session_id").agg(pl.col("user_id").n_unique().alias("n"))["n"].max() == 1
    assert sorted(ev["session_id"].unique().to_list()) == list(range(300))
    assert "attribution" in manifest and manifest["attribution"][1] == "https://rees46.com"


def test_rees46_user_sample_keeps_whole_users_and_reads_gzip(tmp_path):
    gz = tmp_path / "2019-Oct.csv.gz"
    rows = _rees_rows()
    with gzip.open(gz, "wt") as fh:
        fh.write("\n".join(rows) + "\n")
    full = rees46.build(gz, out_dir=tmp_path / "full")
    part = rees46.build(gz, out_dir=tmp_path / "part", user_sample_pct=20)
    ev_full = pl.read_parquet(tmp_path / "full" / "events.parquet")
    ev = pl.read_parquet(tmp_path / "part" / "events.parquet")
    kept = set(ev["user_id"].unique().to_list())
    assert kept == {u for u in ev_full["user_id"].unique().to_list() if rees46.in_user_sample(u, 20)}
    assert 0.08 < len(kept) / 300 < 0.35  # about a fifth of the users
    # every event of a kept user survives
    assert ev.height == ev_full.filter(pl.col("user_id").is_in(list(kept))).height
    assert part["rules"]["user_sample_pct"] == 20 and full["rules"]["user_sample_pct"] == 100
    assert part["steps"]["rows_of_sampled_users"] < full["steps"]["rows_of_sampled_users"]


def test_rees46_sample_rule_and_urls():
    assert rees46.in_user_sample(512_000_000, 100)
    assert sum(rees46.in_user_sample(u, 20) for u in range(500_000_000, 500_010_000)) == pytest.approx(
        2000, rel=0.15
    )
    assert rees46.month_url("2019-Oct") == "https://data.rees46.com/datasets/marketplace/2019-Oct.csv.gz"
    with pytest.raises(ValueError, match="unknown month"):
        rees46.month_url("2021-Jan")
    with pytest.raises(ValueError, match="between 1 and 100"):
        rees46.build("x.csv", user_sample_pct=0)


def test_finalize_rejects_an_empty_result(tmp_path):
    con = bench.connect()
    cols = ", ".join(f"NULL::BIGINT AS {c}" for c in bench.STAGING_COLUMNS)
    con.execute(f"CREATE TABLE staging AS SELECT {cols} WHERE false")
    with pytest.raises(ValueError, match="no events"):
        bench.finalize(con, "staging", tmp_path / "events.parquet")
    con.close()
