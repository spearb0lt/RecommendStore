"""The dbt models over the lake, built from a small lake with known numbers."""

from __future__ import annotations

import duckdb
import pytest

pytest.importorskip("dbt.cli.main")

from reco.stream import events as E
from reco.stream.lake import FLATTEN, LakeWriter
from reco.stream.models import run_models

pytestmark = pytest.mark.slow
DAY1 = 1_798_200_000_000  # 2026-12-25 UTC
DAY2 = DAY1 + 86_400_000


def _impression(
    rid: str, ts: int, policy: str = "for_you", bot: bool = False, simulated: bool = False
) -> dict:
    return E.envelope(
        "impression",
        {
            "request_id": rid, "visitor_id": "v" + rid[:2], "surface": "home_for_you", "page_type": "home",
            "policy_id": policy, "policy_version": "1", "experiment_id": None, "variant": None,
            "is_bot": bot, "is_internal": False, "is_simulated": simulated, "fallback_used": False,
            "latency_ms": 10.0 if policy == "for_you" else 30.0,
            "slate": [
                {"item": 100 + j, "position": j, "score": 1.0, "propensity": 0.5 / (j + 1), "sampled": True, "price": 5.0}
                for j in range(4)
            ],
        },
        ts_ms=ts,
    )  # fmt: skip


def _outcome(eid: str, ts: int, kind: str, item: int, rid: str | None = None, position: int | None = None,
             revenue: int | None = None, bot: bool = False) -> dict:  # fmt: skip
    return E.envelope(
        "outcome",
        {
            "visitor_id": "v1", "request_id": rid, "position": position, "event_type": kind, "item_id": item,
            "dwell_ms": None, "quantity": 1 if kind == "purchase" else None, "revenue_cents": revenue,
            "is_bot": bot, "is_internal": False, "is_simulated": False,
        },
        ts_ms=ts,
        event_id=eid,
    )  # fmt: skip


def _write(lake: LakeWriter, kind: str, events: list[dict], start: int = 0) -> None:
    rows = [row for i, e in enumerate(events) for row in FLATTEN[kind](e, 0, start + i)]
    lake.write_batch(kind, 0, start, start + len(events) - 1, rows)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("lake with space")  # the real profile path has a space in it
    lake = LakeWriter(root / "lake")
    r1, r2, r3, r4, r5 = ("a1" + "0" * 30, "b2" + "0" * 30, "c3" + "0" * 30, "d4" + "0" * 30, "e5" + "0" * 30)
    impressions = [
        _impression(r1, DAY1),
        _impression(r2, DAY1),
        _impression(r3, DAY1, policy="rp3beta"),
        _impression(r4, DAY2),
        _impression(r5, DAY1, bot=True),  # a crawler: left out of every mart
    ]
    _write(lake, "impression", impressions)
    _write(lake, "impression", [impressions[0]], start=5)  # the same event again, as after a backfill
    outcomes = [
        _outcome("o1", DAY1 + 1, "click", 100, r1, 0),
        _outcome("o2", DAY1 + 2, "click", 102, r1, 2),
        _outcome("o3", DAY1 + 3, "add_to_cart", 100, r1, 0),
        _outcome("o4", DAY2 + 1, "purchase", 100, r1, 0, revenue=1999),  # bought the next day
        _outcome("o5", DAY1 + 4, "click", 101, r3, 1),
        _outcome("o6", DAY1 + 5, "click", 555),  # reached by search: no slate
        _outcome("o7", DAY1 + 6, "click", 100, r5, 0, bot=True),
    ]
    _write(lake, "outcome", outcomes)
    _write(lake, "outcome", [outcomes[0]], start=7)
    warehouse = root / "out" / "warehouse.duckdb"
    result = run_models(lake.root, warehouse)
    return result, warehouse


def _rows(warehouse, sql: str) -> list[tuple]:
    con = duckdb.connect(str(warehouse), read_only=True)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def test_build_succeeds_and_every_test_passes(built):
    result, _ = built
    assert result["success"], result
    by_type: dict[str, set[str]] = {}
    for node in result["nodes"]:
        by_type.setdefault(node["type"], set()).add(node["status"])
    assert by_type["model"] <= {"success"} and by_type["test"] == {"pass"}
    names = {n["name"] for n in result["nodes"]}
    assert {"stg_impressions", "stg_outcomes", "fct_policy_surface_daily", "fct_item_daily",
            "fct_position_ctr", "fct_propensity_daily", "slates_are_conserved"} <= names  # fmt: skip


def test_staging_keeps_one_copy_of_a_repeated_event(built):
    _, warehouse = built
    assert _rows(warehouse, "select count(*), count(distinct event_id) from stg_impressions") == [(20, 5)]
    assert _rows(warehouse, "select count(*) from stg_outcomes") == [(7,)]
    assert (
        _rows(warehouse, "select distinct event_date from stg_impressions order by 1")[0][0].isoformat()
        == "2026-12-25"
    )


def test_policy_table_attributes_actions_to_the_slate_and_its_day(built):
    _, warehouse = built
    rows = _rows(
        warehouse,
        """select event_date::varchar, policy_id, slates, items_shown, clicks, carts, purchases, revenue_cents,
                  slates_clicked, round(slate_ctr, 3), round(latency_ms_mean, 1)
           from fct_policy_surface_daily order by 1, 2""",
    )
    assert rows == [
        # two for_you slates on day 1; one of them got two clicks, a cart and (the day after) a purchase
        ("2026-12-25", "for_you", 2, 8, 2, 1, 1, 1999, 1, 0.5, 10.0),
        ("2026-12-25", "rp3beta", 1, 4, 1, 0, 0, 0, 1, 1.0, 30.0),
        ("2026-12-26", "for_you", 1, 4, 0, 0, 0, 0, 0, 0.0, 10.0),
    ]  # the crawler's slate and click appear nowhere


def test_item_table_counts_actions_on_their_own_day(built):
    _, warehouse = built
    rows = dict(
        ((d, item), rest)
        for d, item, *rest in _rows(
            warehouse,
            "select event_date::varchar, item, exposures, clicks, carts, purchases, revenue_cents from fct_item_daily",
        )
    )
    assert rows[("2026-12-25", 100)] == [3, 1, 1, 0, 0]
    assert rows[("2026-12-26", 100)] == [1, 0, 0, 1, 1999]  # shown once on day 2, and the purchase
    assert rows[("2026-12-25", 555)] == [0, 1, 0, 0, 0]  # clicked without ever being recommended


def test_position_and_propensity_tables(built):
    _, warehouse = built
    by_position = _rows(warehouse, "select position, exposures, clicks from fct_position_ctr order by 1")
    assert by_position == [(0, 4, 1), (1, 4, 1), (2, 4, 1), (3, 4, 0)]
    health = _rows(
        warehouse,
        "select policy_id, positions, sampled_share, propensity_min, invalid_propensities "
        "from fct_propensity_daily where event_date = '2026-12-25' order by 1",
    )
    assert health == [("for_you", 8, 1.0, 0.125, 0), ("rp3beta", 4, 1.0, 0.125, 0)]


def test_an_empty_lake_builds_empty_models(tmp_path):
    result = run_models(tmp_path / "nothing here", tmp_path / "w.duckdb")
    assert result["success"], result
    assert _rows(tmp_path / "w.duckdb", "select count(*) from fct_policy_surface_daily") == [(0,)]


def test_report_reads_the_lake_and_the_warehouse_as_they_are(built, tmp_path):
    from reco.features import store as fs
    from reco.stream import report as R

    _, warehouse = built
    lake_root = warehouse.parent.parent / "lake"
    fs.export_feature_tables(warehouse, tmp_path / "feast" / "data")
    found = R.collect("127.0.0.1:1", lake_root, warehouse, tmp_path / "feast")  # no broker on that port
    assert found["stream"]["topics"] == {} and found["stream"]["state"] != "reachable"
    assert found["lake"]["impressions"]["events"] == 5 and found["lake"]["outcomes"]["events"] == 7
    wh = found["warehouse"]
    assert wh["state"] == "built" and wh["tables"]["fct_policy_surface_daily"] == 3
    by = {(r["surface"], r["policy_id"]): r for r in wh["policy_rows"]}
    assert by[("home_for_you", "for_you")]["slates"] == 3 and by[("home_for_you", "for_you")]["clicks"] == 2
    assert by[("home_for_you", "rp3beta")]["slate_ctr"] == 1.0
    assert [r["position"] for r in wh["position_rows"]] == [0, 1, 2, 3]
    assert wh["propensity"]["invalid"] == 0 and wh["propensity"]["positions"] == 16
    assert found["dbt"]["by_kind"]["model"] == {"success": len(wh["tables"])}
    assert set(found["dbt"]["by_kind"]["test"]) == {"pass"}
    views = found["features"]["views"]
    assert views["item_activity_7d"]["keys"] == 5  # four shown items and one reached by search
    assert views["visitor_activity_7d"]["rows"] > 0
    assert found["features"]["registry"] is False

    doc = R.lab_document(found)
    assert doc["kind"] == "pipeline"
    assert [s["id"] for s in doc["data"]["sections"]] == ["stream", "lake", "models", "marts", "features"]
    # 6 impression messages of 4 positions and 8 outcome messages, repeats included: the lake keeps
    # what it was sent, the staging models de-duplicate
    assert doc["data"]["summary"].startswith("32 rows in the lake; warehouse built with 8 models")

    empty = R.collect("127.0.0.1:1", tmp_path / "no-lake", tmp_path / "none.duckdb", tmp_path / "no-feast")
    assert empty["warehouse"]["state"] == "not built" and empty["dbt"] is None
    assert empty["features"]["views"] == {"item_activity_7d": None, "visitor_activity_7d": None}
    # the page says when its rows come from simulated visitors, and whether all of them do
    labels = [b["label"] for b in doc["data"]["badges"]]
    flags = [(r["simulated"], r["only_simulated"]) for r in wh["policy_rows"]]
    want = (
        "All simulated data"
        if all(only for _, only in flags)
        else "Includes simulated data"
        if any(some for some, _ in flags)
        else None
    )
    assert labels == ["local MLOps profile", *([want] if want else [])]
    assert [b["label"] for b in R.lab_document(empty)["data"]["badges"]] == ["local MLOps profile"]
    quiet = R.lab_document(empty)
    assert [s["id"] for s in quiet["data"]["sections"]] == ["stream", "lake", "models", "features"]
