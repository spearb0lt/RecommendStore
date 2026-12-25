"""The API's side of the event stream: a stored event reaches the sink after its commit, built from
the stored row; a rolled-back one never does; a broken sink changes nothing for the shopper."""

from __future__ import annotations

import time

from recoapi.deps import Visitor
from recoapi.models import Impression, Outcome, User
from recoapi.services import events, stream
from recoapi.settings import Settings
from sqlalchemy import select

from reco.stream import events as E
from reco.stream.lake import FLATTEN, IMPRESSION_SCHEMA, OUTCOME_SCHEMA


class Recorder:
    def __init__(self) -> None:
        self.impressions: list[dict] = []
        self.outcomes: list[dict] = []

    def impression(self, row: dict) -> None:
        self.impressions.append(row)

    def outcome(self, row: dict) -> None:
        self.outcomes.append(row)


def ok(resp, status: int = 200):
    assert resp.status_code == status, f"{resp.status_code}: {resp.text[:400]}"
    return resp.json()


def test_no_sink_without_a_broker_address(api):
    assert Settings(session_secret="test-secret-value", reco_kafka_bootstrap="").reco_kafka_bootstrap == ""
    assert stream.SINK not in api.app_state.extras
    assert stream.install(api.app_state) is False  # nothing configured, nothing attached
    assert stream.stats(api.app_state) is None


def test_stored_events_reach_the_sink_with_the_stored_values(api, db):
    sink = Recorder()
    api.app_state.extras[stream.SINK] = sink

    rail = ok(api.get("/v1/recommendations", params={"surface": "home_trending", "k": 6}))
    rid, first = rail["request_id"], rail["items"][0]["item"]["id"]
    assert len(sink.impressions) == 1
    sent = sink.impressions[0]
    assert abs(sent["ts_ms"] - time.time() * 1000) < 60_000  # the real instant, not shifted by a time zone
    stored = db.scalars(select(Impression).where(Impression.request_id == rid)).one()
    assert sent["event_id"] == sent["request_id"] == rid
    assert sent["ts_ms"] == events._ms(stored.ts)  # naive on SQLite, aware on Postgres: the same instant
    assert (sent["surface"], sent["policy_id"], sent["visitor_id"]) == (
        "home_trending",
        stored.policy_id,
        stored.visitor_id,
    )
    assert sent["slate"] == stored.slate and len(sent["slate"]) == 6
    assert "candidates" not in sent and "cart_snapshot" not in sent  # the bulky columns stay in the database

    batch = {"events": [
        {"type": "click", "item_id": first, "request_id": rid, "position": 0},
        {"type": "click", "item_id": 99999},  # not in the catalog: not stored, so not sent
    ]}  # fmt: skip
    assert ok(api.post("/v1/events", json=batch), 202) == {"accepted": 1}
    row = db.scalars(select(Outcome)).one()
    assert sink.outcomes == [
        {
            "event_id": f"o{row.id}",
            "ts_ms": events._ms(row.ts),
            "visitor_id": row.visitor_id,
            "request_id": rid,
            "position": 0,
            "event_type": "click",
            "item_id": first,
            "dwell_ms": None,
            "quantity": None,
            "revenue_cents": None,
            "is_bot": False,
            "is_internal": False,
            "is_simulated": False,
        }
    ]

    # what was sent is exactly what the lake's schemas expect
    for kind, payload, schema in (
        ("impression", sent, IMPRESSION_SCHEMA),
        ("outcome", sink.outcomes[0], OUTCOME_SCHEMA),
    ):
        body = dict(payload)
        event = E.envelope(kind, body, ts_ms=body.pop("ts_ms"), event_id=body.pop("event_id"))
        rows = FLATTEN[kind](E.decode(E.encode(event)), 0, 0)
        assert rows and set(rows[0]) == set(schema.names)


def test_a_rolled_back_event_is_never_sent(api):
    sink = Recorder()
    state = api.app_state
    state.extras[stream.SINK] = sink
    ok(api.get("/v1/session"))
    with api.factory() as db:
        me = Visitor(user=db.scalars(select(User)).first(), is_bot=False, is_internal=False)
        assert events.log_outcome(db, state, me, "click", 3) is True
        db.rollback()
        db.commit()  # an empty commit after the rollback must not send the discarded event
        assert sink.outcomes == []
        assert db.scalars(select(Outcome)).all() == []

        assert events.log_outcome(db, state, me, "click", 4) is True
        assert sink.outcomes == []  # not before the commit
        db.commit()
        assert [o["item_id"] for o in sink.outcomes] == [4]
        db.commit()
        assert len(sink.outcomes) == 1  # and only once


def test_a_broken_sink_does_not_fail_the_request(api, db):
    class Broken:
        def impression(self, row):
            raise RuntimeError("stream is down")

        outcome = impression

    api.app_state.extras[stream.SINK] = Broken()
    rail = ok(api.get("/v1/recommendations", params={"surface": "home_trending"}))
    assert db.scalars(select(Impression).where(Impression.request_id == rail["request_id"])).one()
    metrics_text = api.get("/metrics").text
    assert 'reco_stream_events_total{kind="impression",result="error"}' in metrics_text
