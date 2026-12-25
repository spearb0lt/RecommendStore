"""The event log. Impressions are written when a slate is decided; outcomes when the shopper acts.

Both tables are append-only. Propensities are written here, at decision time, and never recomputed.

In the local MLOps profile every stored event is also sent to a stream (reco/stream). The database
is the system of record, so an event goes to the stream only after its transaction has committed,
and it is built from the stored row: a rolled-back request sends nothing, and a message that is
sent again from the database later (`reco stream backfill`) is identical to the first one.
"""

from __future__ import annotations

import random
from datetime import UTC, datetime
from typing import Any, Protocol

from sqlalchemy import event as sa_event
from sqlalchemy import select
from sqlalchemy.orm import Session

from reco.serving.engine import Slate
from reco.serving.tracing import traced
from recoapi import metrics
from recoapi.deps import Visitor
from recoapi.models import Impression, Outcome
from recoapi.state import AppState


class EventSink(Protocol):
    """Where events go besides the database (a stream, in the local MLOps profile).

    Each row carries `event_id` and `ts_ms` next to the fields of `impression_payload` /
    `outcome_payload`."""

    def impression(self, row: dict[str, Any]) -> None: ...

    def outcome(self, row: dict[str, Any]) -> None: ...


def _ms(ts: datetime) -> int:
    """Epoch milliseconds. SQLite hands a stored time back without its zone; every time this
    application stores is UTC, so a naive value is read as UTC and not as local time."""
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    return int(ts.timestamp() * 1000)


def impression_payload(row: Impression) -> dict[str, Any]:
    """What the stream carries for one stored impression. The candidate pool, the context snapshot
    and the cart stay in the database: they are large and nothing downstream of the stream reads them."""
    return {
        "event_id": row.request_id,
        "ts_ms": _ms(row.ts),
        "request_id": row.request_id,
        "visitor_id": row.visitor_id,
        "surface": row.surface,
        "page_type": row.page_type,
        "policy_id": row.policy_id,
        "policy_version": row.policy_version,
        "experiment_id": row.experiment_id,
        "variant": row.variant,
        "is_bot": bool(row.is_bot),
        "is_internal": bool(row.is_internal),
        "is_simulated": bool(row.is_simulated),
        "fallback_used": bool(row.fallback_used),
        "latency_ms": row.latency_ms,
        "slate": row.slate,
    }


def outcome_payload(row: Outcome) -> dict[str, Any]:
    return {
        "event_id": f"o{row.id}",
        "ts_ms": _ms(row.ts),
        "visitor_id": row.visitor_id,
        "request_id": row.request_id,
        "position": row.position,
        "event_type": row.event_type,
        "item_id": row.item_id,
        "dwell_ms": row.dwell_ms,
        "quantity": row.quantity,
        "revenue_cents": row.revenue_cents,
        "is_bot": bool(row.is_bot),
        "is_internal": bool(row.is_internal),
        "is_simulated": bool(row.is_simulated),
    }


_PENDING = "stream_pending"  # key in Session.info: [(sink, row)] waiting for the commit


def _send_pending(db: Session) -> None:
    pending = db.info.pop(_PENDING, [])
    for sink, row in pending:
        try:
            if isinstance(row, Impression):
                sink.impression(impression_payload(row))
            else:
                sink.outcome(outcome_payload(row))
        except Exception:  # the event is stored; a broken sink must not turn the commit into an error
            metrics.STREAM_EVENTS.labels(
                "impression" if isinstance(row, Impression) else "outcome", "error"
            ).inc()


def _drop_pending(db: Session) -> None:
    db.info.pop(_PENDING, None)


def _to_stream(db: Session, state: AppState, row: Impression | Outcome) -> None:
    """Queue a stored row for the stream. It is sent when, and only when, the session commits."""
    sink: EventSink | None = state.extras.get("sink")
    if sink is None:
        return
    if _PENDING not in db.info and not sa_event.contains(db, "after_commit", _send_pending):
        sa_event.listen(db, "after_commit", _send_pending)
        sa_event.listen(db, "after_rollback", _drop_pending)
    db.info.setdefault(_PENDING, []).append((sink, row))


@traced("reco.log_impression")
def log_impression(
    db: Session,
    state: AppState,
    me: Visitor,
    slate: Slate,
    *,
    page_type: str = "",
    anchor_item: int | None = None,
    cart: list[int] | None = None,
    positions: list[int] | None = None,
    sampled: list[bool] | None = None,
    extra_context: dict[str, Any] | None = None,
    experiment: tuple[str, str] | None = None,
) -> None:
    """Persist one decision. `positions` and `sampled` describe a page cut out of a longer listing."""
    if not slate.items:
        return
    catalog = state.catalog
    positions = positions if positions is not None else list(range(len(slate.items)))
    sampled = sampled if sampled is not None else [True] * len(slate.items)
    if slate.interleave is not None:
        # an interleaved list is not one policy's draw: its positions carry no propensity. The two
        # source slates and their propensities are stored in `interleave_teams`.
        sampled = [False] * len(slate.items)
    rows = [
        {
            "item": item,
            "position": pos,
            "score": score,
            "propensity": prop if is_sampled else None,
            "sampled": is_sampled,
            "price": round(float(catalog.price[item]), 2),
        }
        for item, pos, score, prop, is_sampled in zip(
            slate.items, positions, slate.scores, slate.propensities, sampled, strict=True
        )
    ]
    swap = slate.swap or {}
    if swap.get("swapped"):
        # position-bias intervention: each item keeps the propensity it was drawn with, so the two
        # that traded places also say where they were drawn
        i, j = swap["pair"]
        rows[i]["drawn_position"], rows[j]["drawn_position"] = rows[j]["position"], rows[i]["position"]
    s = state.settings
    keep_pool = s.store_candidates and (
        s.candidate_sample_rate >= 1.0 or random.random() < s.candidate_sample_rate
    )
    row = Impression(
        request_id=slate.request_id,
        visitor_id=me.id,
        persona_id=me.user.persona_id,
        surface=slate.surface,
        page_type=page_type,
        anchor_item_id=anchor_item,
        cart_snapshot=list(cart or []),
        experiment_id=experiment[0] if experiment else None,
        variant=experiment[1] if experiment else None,
        interleave_teams=slate.interleave,
        policy_id=slate.policy.id,
        policy_version=slate.policy.version,
        requested_policy=slate.requested_policy,
        reward_preset=slate.reward_preset,
        exploration=slate.explore.to_json(),
        rng_seed=slate.rng_seed,
        context_snapshot={
            "seed_items": slate.seed_items,
            "notes": slate.notes,
            **({"position_swap": slate.swap} if slate.swap else {}),
            **(extra_context or {}),
        },
        candidates={"ids": slate.pool_ids, "scores": [round(x, 6) for x in slate.pool_scores]}
        if keep_pool
        else None,
        slate=rows,
        position_randomized=bool(swap.get("designated")),
        fallback_used=slate.fallback_used,
        is_bot=me.is_bot,
        is_internal=me.is_internal,
        is_simulated=me.user.is_simulated,
        latency_ms=round(slate.latency_ms, 3),
        dataset_version=catalog.version,
    )
    db.add(row)
    _to_stream(db, state, row)


def owned_requests(db: Session, me: Visitor, request_ids: set[str]) -> set[str]:
    """Of the given request ids, those that were really served to this visitor. An outcome that names
    someone else's request (or an invented one) is still recorded, but without the attribution."""
    ids = {r for r in request_ids if r and len(r) == 32}
    if not ids:
        return set()
    return set(
        db.scalars(
            select(Impression.request_id).where(
                Impression.request_id.in_(ids), Impression.visitor_id == me.id
            )
        )
    )


def log_outcome(
    db: Session,
    state: AppState,
    me: Visitor,
    event_type: str,
    item_id: int,
    *,
    request_id: str | None = None,
    position: int | None = None,
    dwell_ms: int | None = None,
    quantity: int | None = None,
    revenue_cents: int | None = None,
    verified: set[str] | None = None,
) -> bool:
    """Record one outcome. Returns False (and records nothing) for an item that is not in the catalog."""
    if not state.catalog.valid(item_id):
        return False
    if request_id is not None:
        ok = verified if verified is not None else owned_requests(db, me, {request_id})
        if request_id not in ok:
            request_id, position = None, None
    row = Outcome(
        visitor_id=me.id,
        request_id=request_id,
        position=position if request_id else None,
        event_type=event_type,
        item_id=int(item_id),
        dwell_ms=dwell_ms,
        quantity=quantity,
        revenue_cents=revenue_cents,
        is_bot=me.is_bot,
        is_internal=me.is_internal,
        is_simulated=me.user.is_simulated,
    )
    db.add(row)
    metrics.OUTCOMES.labels(event_type).inc()
    _to_stream(db, state, row)
    return True
