"""What the engine needs to know about a shopper: recent interactions, cart, wishlist, purchases."""

from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from recoapi.models import CartLine, Outcome, User, WishlistItem
from recoapi.state import AppState

HISTORY_EVENTS = ("click", "add_to_cart", "wishlist", "purchase")
MAX_EVENTS = 200


@dataclass
class Shopper:
    history: list[int] = field(default_factory=list)  # oldest first, each item once (its latest position)
    viewed: list[int] = field(default_factory=list)
    cart: list[int] = field(default_factory=list)
    wishlist: list[int] = field(default_factory=list)
    purchased: list[int] = field(default_factory=list)


def _dedupe_keep_last(items: list[int]) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for i in reversed(items):
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out[::-1]


def load_shopper(db: Session, state: AppState, user: User) -> Shopper:
    rows = db.execute(
        select(Outcome.item_id, Outcome.event_type)
        .where(Outcome.visitor_id == user.id, Outcome.event_type.in_(HISTORY_EVENTS))
        .order_by(Outcome.ts.desc(), Outcome.id.desc())
        .limit(MAX_EVENTS)
    ).all()[::-1]
    own = [int(r.item_id) for r in rows if state.catalog.valid(r.item_id)]
    viewed = [int(r.item_id) for r in rows if r.event_type == "click" and state.catalog.valid(r.item_id)]
    bought = [int(r.item_id) for r in rows if r.event_type == "purchase" and state.catalog.valid(r.item_id)]
    persona = state.persona(user.persona_id)
    base = persona.history if persona else []
    cart = [
        int(i)
        for i in db.scalars(
            select(CartLine.item_id).where(CartLine.user_id == user.id).order_by(CartLine.added_at)
        )
    ]
    wishlist = [
        int(i)
        for i in db.scalars(
            select(WishlistItem.item_id)
            .where(WishlistItem.user_id == user.id)
            .order_by(WishlistItem.added_at)
        )
    ]
    return Shopper(
        history=_dedupe_keep_last(base + own),
        viewed=_dedupe_keep_last(viewed),
        cart=cart,
        wishlist=wishlist,
        # a persona's dataset history is a list of things they bought (each one is a review)
        purchased=_dedupe_keep_last(base + bought),
    )
