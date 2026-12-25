"""The feature store end to end on a small lake: dbt feature tables -> Feast -> point-in-time reads.

The property under test is the one that matters for training data: a feature value served for an
instant is computed only from events that were over by then.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import pytest

pytest.importorskip("feast")
pytest.importorskip("dbt.cli.main")

from reco.features import store as fs
from reco.stream import events as E
from reco.stream.lake import FLATTEN, LakeWriter
from reco.stream.models import run_models

pytestmark = pytest.mark.slow
D1 = datetime(2026, 12, 25, tzinfo=UTC)


def _ms(day: int, hour: int = 10) -> int:
    return int((D1 + timedelta(days=day, hours=hour)).timestamp() * 1000)


def _impression(rid: str, ts: int, items: list[int]) -> dict:
    return E.envelope(
        "impression",
        {
            "request_id": rid, "visitor_id": "va", "surface": "home_for_you", "page_type": "home",
            "policy_id": "for_you", "policy_version": "1", "experiment_id": None, "variant": None,
            "is_bot": False, "is_internal": False, "is_simulated": False, "fallback_used": False, "latency_ms": 9.0,
            "slate": [
                {"item": item, "position": j, "score": 1.0, "propensity": 0.5, "sampled": True, "price": 5.0}
                for j, item in enumerate(items)
            ],
        },
        ts_ms=ts,
    )  # fmt: skip


def _outcome(
    eid: str, ts: int, kind: str, item: int, visitor: str = "va", revenue: int | None = None
) -> dict:
    return E.envelope(
        "outcome",
        {
            "visitor_id": visitor, "request_id": None, "position": None, "event_type": kind, "item_id": item,
            "dwell_ms": None, "quantity": None, "revenue_cents": revenue,
            "is_bot": False, "is_internal": False, "is_simulated": False,
        },
        ts_ms=ts,
        event_id=eid,
    )  # fmt: skip


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    root = tmp_path_factory.mktemp("feature store")
    lake = LakeWriter(root / "lake")
    impressions = [
        _impression("1" * 32, _ms(0), [100, 200]),
        _impression("2" * 32, _ms(0, 11), [100]),
        _impression("3" * 32, _ms(1), [100]),
    ]
    outcomes = [
        _outcome("o1", _ms(0, 12), "click", 100),
        _outcome("o2", _ms(1, 12), "click", 100),
        _outcome("o3", _ms(1, 13), "purchase", 100, revenue=2500),
        _outcome("o4", _ms(1, 14), "click", 200, visitor="vb"),
    ]
    for kind, events in (("impression", impressions), ("outcome", outcomes)):
        rows = [row for i, e in enumerate(events) for row in FLATTEN[kind](e, 0, i)]
        lake.write_batch(kind, 0, 0, len(events) - 1, rows)
    warehouse = root / "warehouse.duckdb"
    built = run_models(lake.root, warehouse)
    assert built["success"], built
    files = fs.export_feature_tables(warehouse, root / "feast" / "data")
    store = fs.open_store(root / "feast", online="sqlite")
    fs.apply(store, root / "feast" / "data")
    return store, files, root


def _at(frame, when: datetime) -> dict:
    row = frame[frame["event_timestamp"] == when]
    assert len(row) == 1
    return row.iloc[0].to_dict()


def _missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def test_export_writes_one_file_per_view_with_the_join_columns(repo):
    import pyarrow.parquet as pq

    _, files, _ = repo
    assert set(files) == {"item_activity_7d", "visitor_activity_7d"}
    assert pq.read_schema(files["item_activity_7d"]).names == ["item", "feature_ts", *fs.ITEM_FEATURES]
    assert pq.read_schema(files["visitor_activity_7d"]).names == [
        "visitor_id",
        "feature_ts",
        *fs.VISITOR_FEATURES,
    ]
    # item 100 was active on two days: rows for those and for the seven quiet days after
    table = pq.read_table(files["item_activity_7d"]).to_pylist()
    assert sum(r["item"] == 100 for r in table) == 9


def test_a_feature_is_computed_only_from_days_that_were_over(repo):
    store, _, _ = repo
    instants = [
        D1 + timedelta(hours=12),          # during day 1: nothing is known yet
        D1 + timedelta(days=1),            # the instant day 1 closes
        D1 + timedelta(days=1, hours=12),  # during day 2: day 2's click and purchase must not show
        D1 + timedelta(days=2, minutes=1),  # day 2 has closed
        D1 + timedelta(days=8, hours=12),  # day 1 has left the window; day 2 is its last day
        D1 + timedelta(days=9, hours=12),  # the window is empty
        D1 + timedelta(days=12, hours=12),  # the newest row is older than the time-to-live
    ]  # fmt: skip
    frame = fs.historical_items(store, [100] * len(instants), instants)
    got = [_at(frame, when) for when in instants]

    assert all(_missing(got[0][f]) for f in fs.ITEM_FEATURES)
    for row in (got[1], got[2]):
        assert (row["exposures_7d"], row["clicks_7d"], row["purchases_7d"]) == (2, 1, 0)
        assert row["ctr_7d"] == pytest.approx(0.5)
    assert (got[3]["exposures_7d"], got[3]["clicks_7d"], got[3]["purchases_7d"]) == (3, 2, 1)
    assert got[3]["ctr_7d"] == pytest.approx(2 / 3)
    assert (got[4]["exposures_7d"], got[4]["clicks_7d"], got[4]["purchases_7d"]) == (1, 1, 1)
    assert (got[5]["exposures_7d"], got[5]["clicks_7d"]) == (0, 0) and _missing(got[5]["ctr_7d"])
    assert all(_missing(got[6][f]) for f in fs.ITEM_FEATURES)  # stale: missing, not passed off as current


def test_online_store_serves_the_newest_closed_day(repo):
    store, _, _ = repo
    start, end = fs.materialize(store, end=D1 + timedelta(days=2, hours=12))
    assert end - start == fs.TTL
    items = fs.online_item(store, [100, 200, 999])
    assert items["item"] == [100, 200, 999]
    assert (items["exposures_7d"][0], items["clicks_7d"][0], items["purchases_7d"][0]) == (3, 2, 1)
    assert items["ctr_7d"][0] == pytest.approx(2 / 3)
    assert (items["exposures_7d"][1], items["clicks_7d"][1]) == (1, 1)  # item 200: shown once, clicked by vb
    assert items["exposures_7d"][2] is None  # never seen: missing, not zero

    visitors = fs.online_visitor(store, ["va", "vb", "nobody"])
    assert (visitors["clicks_7d"][0], visitors["purchases_7d"][0], visitors["revenue_cents_7d"][0]) == (
        2,
        1,
        2500,
    )
    assert (visitors["clicks_7d"][1], visitors["purchases_7d"][1]) == (1, 0)
    assert visitors["clicks_7d"][2] is None


def _valkey_answers(address: str = fs.VALKEY) -> bool:
    import socket

    host, _, port = address.partition(":")
    try:
        with socket.create_connection((host, int(port)), timeout=1.0) as sock:
            sock.sendall(b"PING\r\n")
            return sock.recv(16).startswith(b"+PONG")
    except OSError:
        return False


@pytest.mark.skipif(not _valkey_answers(), reason=f"no Valkey at {fs.VALKEY} (the core Compose profile)")
def test_online_store_on_valkey_serves_what_the_sqlite_store_serves(repo):
    """Feast's Redis online store against Valkey (PLAN.md lists this as unverified until run). The
    test uses a project name of its own, so its keys are apart from the store's, and removes them."""
    import uuid

    _, _, root = repo
    store = fs.open_store(root / "feast-valkey", online="valkey", project=f"recotest{uuid.uuid4().hex[:10]}")
    try:
        fs.apply(store, root / "feast" / "data")
        fs.materialize(store, end=D1 + timedelta(days=2, hours=12))
        items = fs.online_item(store, [100, 200, 999])
        assert (items["exposures_7d"][0], items["clicks_7d"][0], items["purchases_7d"][0]) == (3, 2, 1)
        assert items["ctr_7d"][0] == pytest.approx(2 / 3)
        assert (items["exposures_7d"][1], items["clicks_7d"][1]) == (1, 1)
        assert items["exposures_7d"][2] is None
        visitors = fs.online_visitor(store, ["va", "vb", "nobody"])
        assert (visitors["clicks_7d"][0], visitors["revenue_cents_7d"][0]) == (2, 2500)
        assert visitors["clicks_7d"][1] == 1 and visitors["clicks_7d"][2] is None
    finally:
        store.teardown()


def test_definitions_and_unknown_store():
    with pytest.raises(ValueError, match="sqlite"):
        fs.open_store(online="memcached")
    assert fs.feature_refs("item_activity_7d")[0] == "item_activity_7d:exposures_7d"
    assert timedelta(days=2) == fs.TTL
