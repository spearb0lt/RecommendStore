"""Session: the anonymous visitor, optional accounts, personas, and "reset my history"."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy import delete, func, select

from reco.serving.policy import SURFACES
from recoapi import schemas as S
from recoapi import security
from recoapi.deps import (
    Db,
    Me,
    State,
    Visitor,
    auth_rate_limit,
    new_anonymous,
    rate_limit,
    set_session_cookie,
)
from recoapi.models import CartLine, Impression, Outcome, User, WishlistItem
from recoapi.services.recs import lab_of
from recoapi.state import AppState, PersonaData

router = APIRouter(prefix="/v1", tags=["session"], dependencies=[Depends(rate_limit)])


def persona_out(state: AppState, p: PersonaData, with_items: bool = True) -> dict[str, Any]:
    return {
        "id": p.id,
        "label": p.label,
        "description": p.description,
        "top_departments": p.top_departments,
        "n_interactions": p.n_interactions,
        "sample_items": state.catalog.cards(p.sample_items) if with_items else [],
    }


def session_out(db, state: AppState, user: User) -> dict[str, Any]:
    persona = state.persona(user.persona_id)
    lab = lab_of(Visitor(user=user, is_bot=False, is_internal=False))
    cart_count = (
        db.scalar(select(func.coalesce(func.sum(CartLine.quantity), 0)).where(CartLine.user_id == user.id))
        or 0
    )
    wishlist_count = (
        db.scalar(select(func.count()).select_from(WishlistItem).where(WishlistItem.user_id == user.id)) or 0
    )
    if persona:
        kind, name = "persona", persona.label
    elif user.kind == "account":
        kind, name = "account", user.name or "Account"
    else:
        kind, name = "anonymous", "Guest"
    return {
        "visitor_id": user.id,
        "kind": kind,
        "display_name": name,
        "email": user.email,
        "persona": persona_out(state, persona) if persona else None,
        "lab": lab,
        "cart_count": int(cart_count),
        "wishlist_count": int(wishlist_count),
        "llm_mode": lab["llm_mode"] or state.settings.llm_mode,
    }


@router.get("/session", response_model=S.Session)
def get_session(me: Me, db: Db, state: State):
    return session_out(db, state, me.user)


@router.post("/session/signup", response_model=S.Session, dependencies=[Depends(auth_rate_limit)])
def sign_up(body: S.SignUp, me: Me, db: Db, state: State):
    email = body.email.lower()
    if me.user.kind == "account":
        raise HTTPException(409, "You are already signed in.")
    if db.scalar(select(User.id).where(User.email == email)):
        raise HTTPException(409, "An account with this email already exists.")
    # the anonymous visitor becomes the account, so their history, cart and wishlist carry over
    me.user.kind, me.user.email, me.user.name = "account", email, body.name.strip()
    me.user.password_hash = security.hash_password(body.password)
    db.flush()
    return session_out(db, state, me.user)


@router.post("/session/signin", response_model=S.Session, dependencies=[Depends(auth_rate_limit)])
def sign_in(body: S.SignIn, me: Me, db: Db, state: State, response: Response):
    account = db.scalar(select(User).where(User.email == body.email.lower()))
    if account is None or not security.check_password(body.password, account.password_hash):
        raise HTTPException(401, "Email or password is incorrect.")
    if account.id != me.user.id and me.user.kind == "anonymous":
        # bring the guest cart and wishlist along, without overwriting what the account already has
        for line in db.scalars(select(CartLine).where(CartLine.user_id == me.user.id)).all():
            if db.get(CartLine, (account.id, line.item_id)) is None:
                db.add(CartLine(user_id=account.id, item_id=line.item_id, quantity=line.quantity, added_at=line.added_at,
                                source_request_id=line.source_request_id, source_position=line.source_position))  # fmt: skip
            db.delete(line)
        for w in db.scalars(select(WishlistItem).where(WishlistItem.user_id == me.user.id)).all():
            if db.get(WishlistItem, (account.id, w.item_id)) is None:
                db.add(WishlistItem(user_id=account.id, item_id=w.item_id, added_at=w.added_at))
            db.delete(w)
        db.flush()
    set_session_cookie(response, state, account.id)
    return session_out(db, state, account)


@router.post("/session/signout", response_model=S.Session)
def sign_out(db: Db, state: State, response: Response):
    user = new_anonymous(db)
    set_session_cookie(response, state, user.id)
    return session_out(db, state, user)


@router.get("/personas", response_model=list[S.Persona])
def personas(state: State):
    return [persona_out(state, p) for p in state.personas.values()]


@router.post("/session/persona", response_model=S.Session)
def select_persona(body: S.PersonaSelect, me: Me, db: Db, state: State):
    if body.persona_id is not None and state.persona(body.persona_id) is None:
        raise HTTPException(404, "Unknown persona.")
    me.user.persona_id = body.persona_id
    db.flush()
    return session_out(db, state, me.user)


# Rows that say an item scrolled into view or how long a page stayed open: counted, never listed.
PASSIVE_EVENTS = ("seen", "dwell")
HISTORY_EVENTS = 50
HISTORY_SHOWN = 20


@router.get("/session/history", response_model=S.History)
def history(me: Me, db: Db, state: State):
    """What the store holds about this visitor: counts, the latest actions, the latest lists shown."""
    counts = dict(
        db.execute(
            select(Outcome.event_type, func.count())
            .where(Outcome.visitor_id == me.id)
            .group_by(Outcome.event_type)
        ).all()
    )
    shown_total = db.scalar(
        select(func.count()).select_from(Impression).where(Impression.visitor_id == me.id)
    )
    first = [
        ts
        for ts in (
            db.scalar(select(func.min(Outcome.ts)).where(Outcome.visitor_id == me.id)),
            db.scalar(select(func.min(Impression.ts)).where(Impression.visitor_id == me.id)),
        )
        if ts is not None
    ]
    rows = db.scalars(
        select(Outcome)
        .where(Outcome.visitor_id == me.id, Outcome.event_type.not_in(PASSIVE_EVENTS))
        .order_by(Outcome.ts.desc(), Outcome.id.desc())
        .limit(HISTORY_EVENTS)
    ).all()
    request_ids = {r.request_id for r in rows if r.request_id}
    surface_of = (
        dict(
            db.execute(
                select(Impression.request_id, Impression.surface).where(
                    Impression.visitor_id == me.id, Impression.request_id.in_(request_ids)
                )
            ).all()
        )
        if request_ids
        else {}
    )
    shown = db.execute(
        select(Impression.ts, Impression.surface, Impression.policy_id, Impression.slate)
        .where(Impression.visitor_id == me.id)
        .order_by(Impression.ts.desc())
        .limit(HISTORY_SHOWN)
    ).all()

    def title(surface: str | None) -> str | None:
        if surface is None:
            return None
        spec = SURFACES.get(surface)
        return spec.title if spec else surface

    def policy_name(policy_id: str) -> str:
        spec = state.engine.book.get(policy_id)
        return spec.name if spec else policy_id

    catalog = state.catalog
    return {
        "since": min(first) if first else None,
        "recommendations_shown": shown_total or 0,
        "events": {str(k): int(v) for k, v in counts.items()},
        "recent_events": [
            {
                "ts": r.ts,
                "type": r.event_type,
                "item": catalog.card(r.item_id) if catalog.valid(r.item_id) else None,
                "from_rail": title(surface_of.get(r.request_id)) if r.request_id else None,
            }
            for r in rows
        ],
        "recent_shown": [
            {
                "ts": ts,
                "surface": surface,
                "title": title(surface) or surface,
                "policy_id": policy_id,
                "policy_name": policy_name(policy_id),
                "items": len(slate or []),
            }
            for ts, surface, policy_id, slate in shown
        ],
    }


@router.post("/session/reset-history", response_model=S.Session)
def reset_history(me: Me, db: Db, state: State):
    """Delete everything this visitor did: events, cart and wishlist. Orders stay with an account."""
    db.execute(delete(Outcome).where(Outcome.visitor_id == me.id))
    db.execute(delete(Impression).where(Impression.visitor_id == me.id))
    db.execute(delete(CartLine).where(CartLine.user_id == me.id))
    db.execute(delete(WishlistItem).where(WishlistItem.user_id == me.id))
    me.user.coupon = None
    db.flush()
    return session_out(db, state, me.user)
