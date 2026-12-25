"""The API side of the stream: an `EventSink` (apps/api/recoapi/services/events.py) that hands
events to a Kafka producer without ever blocking or failing a request.

The producer (librdkafka, through confluent-kafka) queues messages in memory and sends them from
its own thread. If the broker is away the queue fills, further events are dropped and counted, and
the request goes on: the database already has the event. `reco stream backfill` re-sends a time
range from the database when a gap has to be closed.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable
from typing import Any, Protocol

from reco.stream import events as E


class Producer(Protocol):
    """The part of confluent_kafka.Producer that is used."""

    def produce(
        self, topic: str, *, value: bytes, key: bytes, on_delivery: Callable[[Any, Any], None]
    ) -> None: ...

    def poll(self, timeout: float) -> int: ...

    def flush(self, timeout: float) -> int: ...


class StreamSink:
    """Counts what happened to every event: queued, delivered, failed (the broker refused it or it
    timed out), dropped (the local queue was full)."""

    def __init__(
        self,
        producer: Producer,
        on_result: Callable[[str, str], None] | None = None,
        topics: dict[str, str] | None = None,
    ) -> None:
        self._producer = producer
        self._on_result = on_result
        self._topics = dict(topics or E.TOPICS)  # kind -> topic; tests use topics of their own
        self._lock = threading.Lock()
        self._counts: Counter[tuple[str, str]] = Counter()

    def _count(self, kind: str, result: str) -> None:
        with self._lock:
            self._counts[(kind, result)] += 1
        if self._on_result is not None:
            self._on_result(kind, result)

    def _send(self, kind: str, row: dict[str, Any]) -> None:
        payload = dict(row)
        event_id, ts_ms = payload.pop("event_id", None), payload.pop("ts_ms", None)
        event = E.envelope(kind, payload, ts_ms=ts_ms, event_id=event_id)

        def delivered(err: Any, _msg: Any) -> None:
            self._count(kind, "failed" if err is not None else "delivered")

        try:
            # keywords, not positions: the client's fourth positional argument is the partition
            self._producer.produce(
                self._topics[kind], value=E.encode(event), key=E.key_of(event), on_delivery=delivered
            )
            self._count(kind, "queued")
            self._producer.poll(0)  # serve delivery reports; never waits
        except BufferError:
            self._count(kind, "dropped")
        except Exception:  # a broken producer must never fail the request that logged the event
            self._count(kind, "failed")

    def impression(self, row: dict[str, Any]) -> None:
        self._send("impression", row)

    def outcome(self, row: dict[str, Any]) -> None:
        self._send("outcome", row)

    def stats(self) -> dict[str, dict[str, int]]:
        with self._lock:
            out: dict[str, dict[str, int]] = {}
            for (kind, result), n in self._counts.items():
                out.setdefault(kind, {})[result] = n
            return out

    def close(self, timeout: float = 5.0) -> int:
        """Wait up to `timeout` seconds for queued messages. Returns how many are still unsent."""
        try:
            return int(self._producer.flush(timeout))
        except Exception:
            return -1


def producer_config(bootstrap: str, client_id: str = "recoapi") -> dict[str, Any]:
    return {
        "bootstrap.servers": bootstrap,
        "client.id": client_id,
        "enable.idempotence": True,  # no duplicates and no reordering from the producer's own retries
        "acks": "all",
        "compression.type": "zstd",
        "linger.ms": 50,
        "queue.buffering.max.messages": 20_000,  # then events are dropped, not requests delayed
        "message.timeout.ms": 30_000,
        "socket.timeout.ms": 10_000,
    }


def kafka_sink(
    bootstrap: str,
    client_id: str = "recoapi",
    on_result: Callable[[str, str], None] | None = None,
    topics: dict[str, str] | None = None,
) -> StreamSink:
    """A sink on a real broker. Raises ImportError when the `mlops` dependency group is not installed."""
    from confluent_kafka import Producer as KafkaProducer

    return StreamSink(KafkaProducer(producer_config(bootstrap, client_id)), on_result, topics)
