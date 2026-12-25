"""The event log. Impressions are written when a slate is decided; outcomes when the shopper acts.

Both tables are append-only. Propensities are written here, at decision time, and never recomputed.
"""

from __future__ import annotations

import random
from typing import Any, Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session

from reco.serving.engine import Slate
from recoapi import metrics
from recoapi.deps import Visitor
from recoapi.models import Impression, Outcome
from recoapi.state import AppState


class EventSink(Protocol):
    """Where events go besides the database (a stream, in the local MLOps profile)."""

    def impression(self, row: dict[str, Any]) -> None: ...

    def outcome(self, row: dict[str, Any]) -> None: ...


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
    sink: EventSink | None = state.extras.get("sink")
    if sink is not None:
        sink.impression(
            {
                "request_id": slate.request_id,
                "visitor_id": me.id,
                "surface": slate.surface,
                "policy_id": slate.policy.id,
                "slate": rows,
            }
        )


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
    sink: EventSink | None = state.extras.get("sink")
    if sink is not None:
        sink.outcome(
            {
                "visitor_id": me.id,
                "request_id": request_id,
                "position": position,
                "event_type": event_type,
                "item_id": int(item_id),
            }
        )
    return True
