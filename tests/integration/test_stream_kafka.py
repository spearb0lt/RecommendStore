"""The stream against a real Kafka broker: sink -> topics -> worker -> Parquet lake.

Skipped unless a broker answers at RECO_KAFKA_BOOTSTRAP (default 127.0.0.1:9092, the `streaming`
Compose profile) and the `mlops` dependency group is installed. The test uses topics and a consumer
group of its own and deletes the topics afterwards, so it never touches the store's real stream.
"""

from __future__ import annotations

import os
import uuid

import duckdb
import pytest

pytest.importorskip("confluent_kafka")

from reco.stream.lake import LakeWriter
from reco.stream.sink import kafka_sink
from reco.stream.worker import (
    KafkaSource,
    StreamWorker,
    broker_reachable,
    delete_topics,
    ensure_topics,
)

BOOTSTRAP = os.environ.get("RECO_KAFKA_BOOTSTRAP") or "127.0.0.1:9092"
pytestmark = pytest.mark.skipif(not broker_reachable(BOOTSTRAP), reason=f"no Kafka broker at {BOOTSTRAP}")

TS = 1_798_200_000_000


@pytest.fixture()
def topics():
    tag = uuid.uuid4().hex[:10]
    names = {"impression": f"test.{tag}.impressions", "outcome": f"test.{tag}.outcomes"}
    created = ensure_topics(BOOTSTRAP, partitions=3, topics=tuple(names.values()))
    assert set(created.values()) == {"created"}, created
    yield names
    delete_topics(BOOTSTRAP, tuple(names.values()))


def _impression(i: int) -> dict:
    rid = f"{i:032x}"
    return {
        "event_id": rid, "ts_ms": TS + i, "request_id": rid, "visitor_id": f"visitor{i % 7}",
        "surface": "home_for_you", "page_type": "home", "policy_id": "for_you", "policy_version": "1",
        "experiment_id": None, "variant": None, "is_bot": False, "is_internal": False, "is_simulated": True,
        "fallback_used": False, "latency_ms": 10.0,
        "slate": [{"item": j, "position": j, "score": 1.0, "propensity": 0.25, "sampled": True, "price": 5.0} for j in range(4)],
    }  # fmt: skip


def _outcome(i: int) -> dict:
    return {
        "event_id": f"o{i}", "ts_ms": TS + i, "visitor_id": f"visitor{i % 7}", "request_id": None,
        "position": None, "event_type": "click", "item_id": i % 5, "dwell_ms": None, "quantity": None,
        "revenue_cents": None, "is_bot": False, "is_internal": False, "is_simulated": True,
    }  # fmt: skip


def _drain(worker: StreamWorker, want_records: int, tries: int = 40) -> int:
    got = 0
    for _ in range(tries):
        got += worker.step().records
        if got >= want_records:
            break
    return got


def test_events_travel_from_the_sink_to_the_lake_exactly_once(tmp_path, topics):
    sink = kafka_sink(BOOTSTRAP, client_id="pytest", topics=topics)
    for i in range(60):
        sink.impression(_impression(i))
    for i in range(90):
        sink.outcome(_outcome(i))
    assert sink.close(20.0) == 0
    stats = sink.stats()
    assert stats["impression"]["delivered"] == 60 and stats["outcome"]["delivered"] == 90
    assert "failed" not in stats["impression"] and "dropped" not in stats["outcome"]

    lake = LakeWriter(tmp_path)
    group = f"pytest-{uuid.uuid4().hex[:8]}"
    names = tuple(topics.values())

    # a first worker takes part of the stream and stops
    first = StreamWorker(
        KafkaSource(BOOTSTRAP, group, names), lake, max_records=50, max_wait_s=3.0, topics=topics
    )
    taken = _drain(first, 50)
    assert taken >= 50
    first.source.close()

    # a second worker in the same group resumes at the committed offsets and takes the rest
    second = StreamWorker(
        KafkaSource(BOOTSTRAP, group, names), lake, max_records=500, max_wait_s=3.0, topics=topics
    )
    assert taken + _drain(second, 150 - taken) == 150
    lag = second.source.lag()
    assert sum(lag.values()) == 0, lag
    second.source.close()

    impressions = duckdb.sql(
        f"SELECT count(*), count(DISTINCT event_id), count(DISTINCT kafka_partition) FROM read_parquet('{lake.glob('impression')}')"
    ).fetchall()[0]
    outcomes = duckdb.sql(
        f"SELECT count(*), count(DISTINCT event_id) FROM read_parquet('{lake.glob('outcome')}')"
    ).fetchall()[0]
    assert impressions[:2] == (240, 60)  # 60 slates of 4 rows, none missing, none twice
    assert impressions[2] > 1  # seven visitors spread over the partitions
    assert outcomes == (90, 90)

    # one visitor's events are in one partition, in the order they were sent
    order = duckdb.sql(
        f"""SELECT visitor_id, count(DISTINCT kafka_partition), bool_and(in_order) FROM (
                SELECT visitor_id, kafka_partition,
                       ts_ms >= lag(ts_ms, 1, 0) OVER (PARTITION BY visitor_id ORDER BY kafka_offset) AS in_order
                FROM read_parquet('{lake.glob("outcome")}')) GROUP BY visitor_id"""
    ).fetchall()
    assert len(order) == 7 and all(parts == 1 and in_order for _, parts, in_order in order)
