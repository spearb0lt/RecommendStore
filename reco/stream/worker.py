"""The stream worker: Kafka -> Parquet lake.

One loop: read a batch, turn each message into rows, write the rows of every (topic, partition)
as files, then commit the offsets. The order matters. Offsets are committed only after the files
exist, so a crash can repeat work but cannot lose an event, and the lake writer makes the repeat
harmless (reco/stream/lake.py).

The Kafka client sits behind a small protocol so that the loop is tested without a broker;
`KafkaSource` adapts confluent-kafka to it.
"""

from __future__ import annotations

import contextlib
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from reco.stream import events as E
from reco.stream.lake import FLATTEN, LakeFile, LakeWriter

GROUP_ID = "reco-lake-writer"


@dataclass(frozen=True)
class Record:
    topic: str
    partition: int
    offset: int
    value: bytes


class Source(Protocol):
    def poll(self, max_records: int, timeout_s: float) -> list[Record]:
        """Up to `max_records` messages, in offset order within a partition; [] when none arrived."""

    def commit(self, next_offsets: dict[tuple[str, int], int]) -> None:
        """Store, per (topic, partition), the offset of the next message to read."""

    def close(self) -> None: ...


@dataclass
class BatchReport:
    records: int = 0
    rows: int = 0
    unreadable: int = 0
    files: list[LakeFile] = field(default_factory=list)
    committed: dict[tuple[str, int], int] = field(default_factory=dict)
    seconds: float = 0.0


class StreamWorker:
    def __init__(
        self,
        source: Source,
        lake: LakeWriter,
        max_records: int = 2_000,
        max_wait_s: float = 2.0,
        on_rows: Callable[[str, list[dict[str, Any]]], None] | None = None,
        topics: dict[str, str] | None = None,
    ) -> None:
        self.source = source
        self.lake = lake
        self.kinds = {topic: kind for kind, topic in (topics or E.TOPICS).items()}
        self.max_records = max_records
        self.max_wait_s = max_wait_s
        self.on_rows = on_rows  # called after a batch is durable, with (kind, rows): streaming features
        self.totals = BatchReport()

    def step(self) -> BatchReport:
        """Consume one batch. Returns an empty report when nothing arrived."""
        t0 = time.time()
        report = BatchReport()
        records = self.source.poll(self.max_records, self.max_wait_s)
        if not records:
            return report
        groups: dict[tuple[str, int], list[Record]] = defaultdict(list)
        for r in records:
            groups[(r.topic, r.partition)].append(r)
        durable: list[tuple[str, list[dict[str, Any]]]] = []
        for (topic, partition), group in sorted(groups.items()):
            kind = self.kinds.get(topic)
            first, last = group[0].offset, group[-1].offset
            if kind is None:  # a topic this worker does not know: skip its messages, keep going
                report.unreadable += len(group)
                report.committed[(topic, partition)] = last + 1
                continue
            rows: list[dict[str, Any]] = []
            for r in group:
                event = E.decode(r.value)
                if event is None or event["kind"] != kind:
                    report.unreadable += 1
                    continue
                rows.extend(FLATTEN[kind](event, r.partition, r.offset))
            report.files.extend(self.lake.write_batch(kind, partition, first, last, rows))
            report.rows += len(rows)
            report.committed[(topic, partition)] = last + 1
            durable.append((kind, rows))
        report.records = len(records)
        self.source.commit(report.committed)  # only now: the files of this batch are on disk
        if self.on_rows is not None:
            for kind, rows in durable:
                if rows:
                    self.on_rows(kind, rows)
        report.seconds = time.time() - t0
        self.totals.records += report.records
        self.totals.rows += report.rows
        self.totals.unreadable += report.unreadable
        self.totals.files.extend(report.files)
        self.totals.committed.update(report.committed)
        return report

    def run(
        self,
        should_stop: Callable[[], bool] = lambda: False,
        idle_exit_s: float | None = None,
        log: Callable[[str], None] | None = None,
    ) -> BatchReport:
        """Loop until `should_stop()` is true, or until nothing has arrived for `idle_exit_s`."""
        last_data = time.time()
        try:
            while not should_stop():
                report = self.step()
                if report.records:
                    last_data = time.time()
                    if log is not None:
                        log(
                            f"{report.records} messages -> {report.rows} rows in {len(report.files)} file(s), "
                            f"{report.unreadable} unreadable ({report.seconds:.2f}s)"
                        )
                elif idle_exit_s is not None and time.time() - last_data >= idle_exit_s:
                    break
        finally:
            self.source.close()
        return self.totals


class KafkaSource:
    """confluent-kafka behind the `Source` protocol. Offsets are committed by the worker only."""

    def __init__(
        self, bootstrap: str, group_id: str = GROUP_ID, topics: tuple[str, ...] | None = None
    ) -> None:
        from confluent_kafka import Consumer

        self._consumer = Consumer(
            {
                "bootstrap.servers": bootstrap,
                "group.id": group_id,
                "enable.auto.commit": False,
                "enable.auto.offset.store": False,
                "auto.offset.reset": "earliest",
                "isolation.level": "read_committed",
                "max.poll.interval.ms": 300_000,
            }
        )
        self._consumer.subscribe(list(topics or E.TOPICS.values()))

    def poll(self, max_records: int, timeout_s: float) -> list[Record]:
        out: list[Record] = []
        for msg in self._consumer.consume(num_messages=max_records, timeout=timeout_s):
            if msg.error() is not None or msg.value() is None:
                continue
            out.append(Record(msg.topic(), msg.partition(), msg.offset(), msg.value()))
        out.sort(key=lambda r: (r.topic, r.partition, r.offset))
        return out

    def commit(self, next_offsets: dict[tuple[str, int], int]) -> None:
        from confluent_kafka import TopicPartition

        if next_offsets:
            self._consumer.commit(
                offsets=[TopicPartition(t, p, o) for (t, p), o in next_offsets.items()], asynchronous=False
            )

    def lag(self) -> dict[str, int]:
        """Messages not yet consumed, per topic, for the partitions assigned to this consumer."""
        out: dict[str, int] = defaultdict(int)
        for tp in self._consumer.assignment():
            _low, high = self._consumer.get_watermark_offsets(tp, timeout=5.0, cached=False)
            position = self._consumer.position([tp])[0].offset
            if position < 0:  # nothing read yet: the committed offset, else the beginning
                committed = self._consumer.committed([tp], timeout=5.0)[0].offset
                position = committed if committed >= 0 else _low
            out[tp.topic] += max(0, high - position)
        return dict(out)

    def close(self) -> None:
        self._consumer.close()


def group_lag(
    bootstrap: str,
    group_id: str = "reco-lake-writer",
    topics: tuple[str, ...] | None = None,
    timeout_s: float = 5.0,
) -> dict[str, dict[str, int]]:
    """Per topic: messages on the broker, and how many the lake writer's group has not committed
    yet. Reads offsets only; it does not join the group, so a running worker is not disturbed."""
    from confluent_kafka import Consumer, TopicPartition

    consumer = Consumer({"bootstrap.servers": bootstrap, "group.id": group_id, "enable.auto.commit": False})
    out: dict[str, dict[str, int]] = {}
    try:
        known = consumer.list_topics(timeout=timeout_s).topics
        for topic in topics or E.TOPICS.values():
            meta = known.get(topic)
            if meta is None or meta.error is not None:
                continue
            parts = [TopicPartition(topic, p) for p in meta.partitions]
            committed = {tp.partition: tp.offset for tp in consumer.committed(parts, timeout=timeout_s)}
            messages = lag = 0
            for tp in parts:
                low, high = consumer.get_watermark_offsets(tp, timeout=timeout_s, cached=False)
                done = committed.get(tp.partition, -1)
                messages += high - low
                lag += max(0, high - (done if done >= 0 else low))
            out[topic] = {"partitions": len(parts), "messages": int(messages), "lag": int(lag)}
    finally:
        consumer.close()
    return out


def ensure_topics(
    bootstrap: str, partitions: int = 3, timeout_s: float = 15.0, topics: tuple[str, ...] | None = None
) -> dict[str, str]:
    """Create the topics when they do not exist. Returns topic -> 'created' | 'exists' | error text."""
    from confluent_kafka.admin import AdminClient, NewTopic

    names = tuple(topics or E.TOPICS.values())
    admin = AdminClient({"bootstrap.servers": bootstrap})
    existing = set(admin.list_topics(timeout=timeout_s).topics)
    out = {t: "exists" for t in names if t in existing}
    wanted = [
        NewTopic(t, num_partitions=partitions, replication_factor=1) for t in names if t not in existing
    ]
    if wanted:
        for topic, future in admin.create_topics(wanted, operation_timeout=timeout_s).items():
            try:
                future.result(timeout=timeout_s)
                out[topic] = "created"
            except Exception as exc:
                out[topic] = f"{type(exc).__name__}: {exc}"
    return out


def delete_topics(bootstrap: str, topics: tuple[str, ...], timeout_s: float = 15.0) -> None:
    """Remove topics (the tests' own; the two real ones are never passed here)."""
    from confluent_kafka.admin import AdminClient

    admin = AdminClient({"bootstrap.servers": bootstrap})
    for future in admin.delete_topics(list(topics), operation_timeout=timeout_s).values():
        with contextlib.suppress(Exception):  # already gone
            future.result(timeout=timeout_s)


def broker_reachable(bootstrap: str, timeout_s: float = 3.0) -> bool:
    try:
        from confluent_kafka.admin import AdminClient

        AdminClient({"bootstrap.servers": bootstrap}).list_topics(timeout=timeout_s)
        return True
    except Exception:
        return False
