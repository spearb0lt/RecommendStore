"""The event stream without a broker: the envelope, the API-side sink, the lake writer and the
worker loop. The Kafka client is behind two small protocols, so fakes stand in for it here; the
same code against a real broker is covered by tests/integration/test_stream_kafka.py."""

from __future__ import annotations

import duckdb
import pyarrow.parquet as pq
import pytest

from reco.stream import events as E
from reco.stream.lake import IMPRESSION_SCHEMA, OUTCOME_SCHEMA, LakeWriter, day_of, flatten_impression
from reco.stream.sink import StreamSink, producer_config
from reco.stream.worker import Record, StreamWorker

DAY1 = 1_798_200_000_000  # 2026-12-25 UTC
DAY2 = DAY1 + 86_400_000


def impression(request_id: str, ts_ms: int = DAY1, n: int = 3, visitor: str = "v1") -> dict:
    return E.envelope(
        "impression",
        {
            "request_id": request_id,
            "visitor_id": visitor,
            "surface": "home_for_you",
            "page_type": "home",
            "policy_id": "for_you",
            "policy_version": "1",
            "experiment_id": None,
            "variant": None,
            "is_bot": False,
            "is_internal": False,
            "is_simulated": True,
            "fallback_used": False,
            "latency_ms": 12.5,
            "slate": [
                {"item": 10 + i, "position": i, "score": 1.0 / (i + 1), "propensity": 0.2, "sampled": True, "price": 9.99}
                for i in range(n)
            ],
        },
        ts_ms=ts_ms,
    )  # fmt: skip


def outcome(event_id: str, ts_ms: int = DAY1, visitor: str = "v1", request_id: str | None = "r1") -> dict:
    return E.envelope(
        "outcome",
        {
            "visitor_id": visitor,
            "request_id": request_id,
            "position": 0 if request_id else None,
            "event_type": "click",
            "item_id": 10,
            "dwell_ms": None,
            "quantity": None,
            "revenue_cents": None,
            "is_bot": False,
            "is_internal": False,
            "is_simulated": True,
        },
        ts_ms=ts_ms,
        event_id=event_id,
    )


# ----------------------------------------------------------------------------- envelope


def test_envelope_round_trip_and_ids():
    imp = impression("a" * 32)
    assert imp["event_id"] == "a" * 32  # an impression is identified by its request id
    assert E.decode(E.encode(imp)) == imp
    assert E.key_of(imp) == b"v1"  # one visitor, one partition, in order
    first, second = outcome_id(), outcome_id()
    assert first != second and len(first) == 32
    with pytest.raises(ValueError):
        E.envelope("view", {})


def outcome_id() -> str:
    return E.envelope("outcome", {"visitor_id": "v"})["event_id"]


@pytest.mark.parametrize(
    "raw",
    [
        b"not json",
        b"[]",
        b'{"schema": 2, "kind": "outcome", "event_id": "x", "ts_ms": 1, "payload": {}}',
        b'{"schema": 1, "kind": "view", "event_id": "x", "ts_ms": 1, "payload": {}}',
        b'{"schema": 1, "kind": "outcome", "event_id": "x", "ts_ms": "now", "payload": {}}',
        b'{"schema": 1, "kind": "outcome", "event_id": "x", "ts_ms": 1, "payload": []}',
    ],
)
def test_decode_refuses_what_it_cannot_read(raw):
    assert E.decode(raw) is None


# ----------------------------------------------------------------------------- sink


class FakeProducer:
    def __init__(self, full_after: int | None = None, broken: bool = False, fail: bool = False) -> None:
        self.sent: list[tuple[str, bytes, bytes]] = []
        self.callbacks: list = []
        self.full_after, self.broken, self.fail = full_after, broken, fail

    def produce(self, topic, *, value, key, on_delivery):  # keyword-only, as the sink must call it
        if self.broken:
            raise RuntimeError("producer is closed")
        if self.full_after is not None and len(self.sent) >= self.full_after:
            raise BufferError("queue full")
        self.sent.append((topic, value, key))
        self.callbacks.append(on_delivery)

    def poll(self, timeout):
        assert timeout == 0  # a request must never wait for the broker
        for cb in self.callbacks:
            cb("broker said no" if self.fail else None, None)
        n, self.callbacks = len(self.callbacks), []
        return n

    def flush(self, timeout):
        return self.poll(0) * 0


def test_sink_sends_an_envelope_keyed_by_visitor_and_counts_delivery():
    producer = FakeProducer()
    seen: list[tuple[str, str]] = []
    sink = StreamSink(producer, on_result=lambda kind, result: seen.append((kind, result)))
    sink.impression(
        {"event_id": "r" * 32, "ts_ms": DAY1, "request_id": "r" * 32, "visitor_id": "v9", "slate": []}
    )
    sink.outcome(
        {"event_id": "o17", "ts_ms": DAY1 + 5, "visitor_id": "v9", "event_type": "click", "item_id": 3}
    )

    (t1, v1, k1), (t2, v2, k2) = producer.sent
    assert (t1, t2) == (E.TOPIC_IMPRESSIONS, E.TOPIC_OUTCOMES)
    assert k1 == k2 == b"v9"
    first, second = E.decode(v1), E.decode(v2)
    assert first["event_id"] == "r" * 32 and first["ts_ms"] == DAY1
    assert second["event_id"] == "o17" and second["ts_ms"] == DAY1 + 5
    assert (
        "event_id" not in second["payload"] and "ts_ms" not in second["payload"]
    )  # they live in the envelope
    assert sink.stats() == {
        "impression": {"queued": 1, "delivered": 1},
        "outcome": {"queued": 1, "delivered": 1},
    }
    assert ("outcome", "delivered") in seen
    assert sink.close() == 0


def test_sink_never_raises_when_the_queue_is_full_or_the_producer_is_broken():
    full = StreamSink(FakeProducer(full_after=1))
    full.outcome({"visitor_id": "v", "event_type": "click", "item_id": 1})
    full.outcome({"visitor_id": "v", "event_type": "click", "item_id": 2})
    assert full.stats()["outcome"]["dropped"] == 1

    broken = StreamSink(FakeProducer(broken=True))
    broken.impression({"request_id": "r" * 32, "visitor_id": "v", "slate": []})
    assert broken.stats() == {"impression": {"failed": 1}}

    refused = StreamSink(FakeProducer(fail=True))
    refused.outcome({"visitor_id": "v", "event_type": "click", "item_id": 1})
    assert refused.stats()["outcome"] == {"queued": 1, "failed": 1}


def test_producer_settings_prefer_dropping_to_blocking():
    cfg = producer_config("127.0.0.1:9092")
    assert cfg["enable.idempotence"] is True and cfg["acks"] == "all"
    assert cfg["queue.buffering.max.messages"] <= 50_000  # a bounded queue: then events are dropped


# ----------------------------------------------------------------------------- lake


def test_flatten_impression_gives_one_typed_row_per_position():
    event = impression("r" * 32, n=3)
    event["payload"]["slate"].append({"position": 3})  # no item: skipped
    event["payload"]["slate"].append("garbage")
    event["payload"]["slate"][1]["propensity"] = None  # an unsampled position has no propensity
    rows = flatten_impression(event, partition=2, offset=41)
    assert [r["item"] for r in rows] == [10, 11, 12]
    assert rows[1]["propensity"] is None and rows[0]["propensity"] == 0.2
    assert {r["slate_size"] for r in rows} == {5}
    assert {(r["kafka_partition"], r["kafka_offset"]) for r in rows} == {(2, 41)}
    assert set(rows[0]) == set(IMPRESSION_SCHEMA.names)
    assert flatten_impression(E.envelope("impression", {"request_id": "x", "slate": None}), 0, 0) == []


def _records(events: list[dict], topic: str, partition: int = 0, start: int = 0) -> list[Record]:
    return [Record(topic, partition, start + i, E.encode(e)) for i, e in enumerate(events)]


class FakeSource:
    """A log per (topic, partition) with a committed offset, like a consumer group sees it."""

    def __init__(self, fail_commits: int = 0) -> None:
        self.log: dict[tuple[str, int], list[bytes]] = {}
        self.committed: dict[tuple[str, int], int] = {}
        self.position: dict[tuple[str, int], int] = {}
        self.fail_commits = fail_commits
        self.calls: list[str] = []

    def add(self, topic: str, partition: int, values: list[bytes]) -> None:
        self.log.setdefault((topic, partition), []).extend(values)

    def restart(self) -> None:
        self.position = dict(self.committed)

    def poll(self, max_records, timeout_s):
        self.calls.append("poll")
        out: list[Record] = []
        for (topic, partition), values in sorted(self.log.items()):
            at = self.position.get((topic, partition), self.committed.get((topic, partition), 0))
            take = values[at : at + max_records - len(out)]
            out.extend(Record(topic, partition, at + i, v) for i, v in enumerate(take))
            self.position[(topic, partition)] = at + len(take)
        return out

    def commit(self, next_offsets):
        self.calls.append("commit")
        if self.fail_commits:
            self.fail_commits -= 1
            raise RuntimeError("the worker died before the commit")
        self.committed.update(next_offsets)

    def close(self):
        self.calls.append("close")


def _count(lake: LakeWriter, kind: str) -> tuple[int, int]:
    pattern = lake.glob(kind)
    return duckdb.sql(
        f"SELECT count(*), count(DISTINCT (event_id, coalesce(position, -1))) FROM read_parquet('{pattern}')"
    ).fetchall()[0]


def test_write_batch_partitions_by_day_and_replaces_a_repeated_range(tmp_path):
    lake = LakeWriter(tmp_path)
    rows = flatten_impression(impression("a" * 32, DAY1), 0, 5) + flatten_impression(
        impression("b" * 32, DAY2), 0, 6
    )
    files = lake.write_batch("impression", 0, 5, 6, rows)
    assert [(f.day, f.rows) for f in files] == [(day_of(DAY1), 3), (day_of(DAY2), 3)]
    assert files[0].path.name == "part-p000-000000000005-000000000006.parquet"
    assert pq.read_schema(files[0].path).equals(IMPRESSION_SCHEMA)
    assert not list(tmp_path.rglob("*.tmp"))  # files appear under their final name only

    # the same offsets again, as after a crash before the commit, now with one more message
    more = rows + flatten_impression(impression("c" * 32, DAY2), 0, 7)
    lake.write_batch("impression", 0, 5, 7, more)
    assert _count(lake, "impression") == (9, 9)  # nothing twice
    assert sorted(f.first_offset for f in lake.files("impression")) == [5, 5]

    # another partition and an earlier range are left alone
    lake.write_batch("impression", 1, 5, 5, flatten_impression(impression("d" * 32, DAY1), 1, 5))
    lake.write_batch("impression", 0, 8, 8, flatten_impression(impression("e" * 32, DAY1), 0, 8))
    assert _count(lake, "impression") == (15, 15)
    with pytest.raises(ValueError):
        lake.write_batch("impression", 0, 9, 8, [])


def test_worker_writes_then_commits_and_survives_unreadable_messages(tmp_path):
    source = FakeSource()
    source.add(
        E.TOPIC_IMPRESSIONS, 0, [E.encode(impression("a" * 32)), b"junk", E.encode(impression("b" * 32))]
    )
    source.add(E.TOPIC_OUTCOMES, 1, [E.encode(outcome("o1")), E.encode(impression("z" * 32))])  # wrong kind
    source.add("some.other.topic", 0, [b"x", b"y"])
    after_commit: list[tuple[str, int]] = []
    worker = StreamWorker(
        source, LakeWriter(tmp_path), on_rows=lambda kind, rows: after_commit.append((kind, len(rows)))
    )
    report = worker.step()

    assert report.records == 7 and report.rows == 7  # 2 slates of 3 + 1 outcome
    assert report.unreadable == 4  # junk, the wrong kind, and the two messages of the unknown topic
    assert source.committed == {
        (E.TOPIC_IMPRESSIONS, 0): 3,
        (E.TOPIC_OUTCOMES, 1): 2,
        ("some.other.topic", 0): 2,
    }  # an unreadable message is skipped for good: it must not block the partition
    assert source.calls == ["poll", "commit"]
    assert after_commit == [("impression", 6), ("outcome", 1)]
    assert pq.read_schema(report.files[-1].path).equals(OUTCOME_SCHEMA)
    assert worker.step().records == 0  # nothing new: no file, no commit
    assert source.calls == ["poll", "commit", "poll"]


def test_a_crash_between_write_and_commit_duplicates_nothing(tmp_path):
    lake = LakeWriter(tmp_path)
    source = FakeSource(fail_commits=1)
    source.add(E.TOPIC_OUTCOMES, 0, [E.encode(outcome(f"o{i}")) for i in range(4)])
    with pytest.raises(RuntimeError):
        StreamWorker(source, lake).step()  # the files are written, the offsets are not committed
    assert _count(lake, "outcome") == (4, 4)

    source.restart()  # a new worker starts from the committed offset: 0 again
    source.add(E.TOPIC_OUTCOMES, 0, [E.encode(outcome(f"o{i}")) for i in range(4, 7)])
    worker = StreamWorker(source, lake, max_records=5)
    assert worker.step().records == 5
    assert worker.step().records == 2
    rows, distinct = _count(lake, "outcome")
    assert rows == distinct == 7
    assert source.committed[(E.TOPIC_OUTCOMES, 0)] == 7


def test_run_stops_when_idle_and_closes_the_source(tmp_path):
    source = FakeSource()
    source.add(E.TOPIC_OUTCOMES, 0, [E.encode(outcome("o1", DAY1)), E.encode(outcome("o2", DAY2))])
    lines: list[str] = []
    totals = StreamWorker(source, LakeWriter(tmp_path), max_wait_s=0.0).run(idle_exit_s=0.0, log=lines.append)
    assert totals.records == 2 and len(totals.files) == 2
    assert source.calls[-1] == "close" and "2 messages -> 2 rows" in lines[0]


def test_summary_counts_rows_and_events(tmp_path):
    lake = LakeWriter(tmp_path)
    assert lake.summary()["impressions"] == {
        "files": 0,
        "rows": 0,
        "bytes": 0,
        "first_day": None,
        "last_day": None,
    }
    lake.write_batch("impression", 0, 0, 1, flatten_impression(impression("a" * 32, DAY1), 0, 0)
                     + flatten_impression(impression("b" * 32, DAY2), 0, 1))  # fmt: skip
    s = lake.summary()["impressions"]
    assert (s["files"], s["rows"], s["events"]) == (2, 6, 2)
    assert (s["first_day"], s["last_day"]) == (day_of(DAY1), day_of(DAY2)) and s["bytes"] > 0
