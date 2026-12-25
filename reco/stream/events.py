"""The messages on the event stream: two topics, one JSON envelope.

    reco.impressions.v1   one message per served slate (the decision, with propensities)
    reco.outcomes.v1      one message per shopper action (click, add to cart, purchase, ...)

The key of every message is the visitor id, so one visitor's events stay in one partition and in
order. The topic name carries the schema version: a change that an old reader cannot ignore gets
a new topic, not a silent change of meaning.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

import orjson

SCHEMA_VERSION = 1
TOPIC_IMPRESSIONS = "reco.impressions.v1"
TOPIC_OUTCOMES = "reco.outcomes.v1"
TOPICS = {"impression": TOPIC_IMPRESSIONS, "outcome": TOPIC_OUTCOMES}
KINDS = {topic: kind for kind, topic in TOPICS.items()}


def envelope(
    kind: str, payload: dict[str, Any], ts_ms: int | None = None, event_id: str | None = None
) -> dict[str, Any]:
    """Wrap a payload. `event_id` identifies the message for de-duplication downstream: an
    impression's is its request id (already unique); an outcome gets a random one."""
    if kind not in TOPICS:
        raise ValueError(f"unknown event kind {kind!r}")
    if event_id is None:
        event_id = str(payload["request_id"]) if kind == "impression" else uuid.uuid4().hex
    return {
        "schema": SCHEMA_VERSION,
        "kind": kind,
        "event_id": event_id,
        "ts_ms": int(time.time() * 1000) if ts_ms is None else int(ts_ms),
        "payload": payload,
    }


def encode(event: dict[str, Any]) -> bytes:
    return orjson.dumps(event)


def decode(raw: bytes) -> dict[str, Any] | None:
    """The envelope, or None for a message this version cannot read (it is counted, never fatal:
    one bad message must not stop the worker)."""
    try:
        event = orjson.loads(raw)
    except orjson.JSONDecodeError:
        return None
    if (
        not isinstance(event, dict)
        or event.get("schema") != SCHEMA_VERSION
        or event.get("kind") not in TOPICS
        or not isinstance(event.get("payload"), dict)
        or not isinstance(event.get("event_id"), str)
        or not isinstance(event.get("ts_ms"), int)
    ):
        return None
    return event


def key_of(event: dict[str, Any]) -> bytes:
    return str(event["payload"].get("visitor_id", "")).encode("utf-8")
