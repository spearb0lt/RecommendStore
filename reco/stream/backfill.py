"""Send events that are already in the database to the stream again.

The API sends an event to the stream after it is committed. If the broker was away longer than
the producer's queue lasts, those events are in the database and not in the lake. This reads a
time range back from the two tables and sends the same messages the API would have sent: same
payload, same event id, same timestamp. The lake's models keep one row per event id, so sending
an event twice is harmless.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any


def backfill(
    bootstrap: str,
    since_hours: float = 24.0,
    limit: int | None = None,
    database_url: str | None = None,
    sink: Any | None = None,
    batch: int = 500,
) -> dict[str, int]:
    """Returns how many impressions and outcomes were handed to the producer, and how many were
    still unsent when it was closed (0 when the broker took everything)."""
    from recoapi.db import make_engine, make_session_factory
    from recoapi.models import Impression, Outcome
    from recoapi.services.events import impression_payload, outcome_payload
    from recoapi.settings import get_settings
    from sqlalchemy import select

    if sink is None:
        from reco.stream.sink import kafka_sink

        sink = kafka_sink(bootstrap, client_id="reco-backfill")
    factory = make_session_factory(make_engine(database_url or get_settings().database_url))
    since = datetime.now(UTC) - timedelta(hours=since_hours)
    sent = {"impression": 0, "outcome": 0}
    with factory() as db:
        for kind, model, order, build, send in (
            ("impression", Impression, Impression.ts, impression_payload, sink.impression),
            ("outcome", Outcome, Outcome.id, outcome_payload, sink.outcome),
        ):
            query = select(model).where(model.ts >= since).order_by(order)
            if limit is not None:
                query = query.limit(limit)
            for row in db.scalars(query.execution_options(yield_per=batch)):
                send(build(row))
                sent[kind] += 1
    return {**sent, "unsent": max(0, int(sink.close(30.0)))}
