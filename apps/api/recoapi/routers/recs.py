"""Recommendations and event ingest."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Response

from reco.serving.policy import SURFACES
from recoapi import schemas as S
from recoapi.deps import Db, Me, State, rate_limit
from recoapi.services import events, recs

router = APIRouter(prefix="/v1", tags=["recommendations"], dependencies=[Depends(rate_limit)])

ANCHORED = {"pdp_similar", "pdp_bundle", "atc_goes_with"}
LISTING = {"listing_recommended", "search_rerank"}  # served through /v1/items and /v1/search


@router.get("/home", response_model=S.HomeResponse)
def home(me: Me, db: Db, state: State):
    return recs.serve_home(db, state, me)


@router.get("/recommendations", response_model=S.RecResponse)
def recommendations(
    me: Me,
    db: Db,
    state: State,
    surface: S.Surface,
    item_id: int | None = None,
    category_id: int | None = None,
    k: Annotated[int | None, Query(ge=1, le=48)] = None,
    exclude: Annotated[list[int] | None, Query(max_length=200)] = None,
):
    if surface in LISTING:
        raise HTTPException(400, f"{surface} is served by the listing and search endpoints.")
    if surface in ANCHORED:
        if item_id is None:
            raise HTTPException(400, f"{surface} needs item_id.")
        if not state.catalog.valid(item_id):
            raise HTTPException(404, "This product does not exist.")
    assert surface in SURFACES
    return recs.serve(db, state, me, surface, anchor_item=item_id, k=k, exclude=set(exclude or ()))


@router.post("/events", response_model=S.Accepted, status_code=202)
def ingest(batch: S.EventBatch, me: Me, db: Db, state: State, response: Response):
    """Browser-side outcomes: seen, click, dwell. Cart, wishlist and purchase events are recorded by
    their own endpoints, so those types are ignored here."""
    allowed = {"seen", "click", "dwell"}
    verified = events.owned_requests(db, me, {e.request_id for e in batch.events if e.request_id})
    accepted = 0
    seen_keys: set[tuple[str, int]] = set()
    for e in batch.events:
        if e.type not in allowed:
            continue
        if e.type == "seen":
            # a tile is "seen" at most once per request, and only as part of a real request
            if e.request_id not in verified or e.position is None or (e.request_id, e.position) in seen_keys:
                continue
            seen_keys.add((e.request_id, e.position))
        accepted += int(
            events.log_outcome(
                db,
                state,
                me,
                e.type,
                e.item_id,
                request_id=e.request_id,
                position=e.position,
                dwell_ms=e.dwell_ms if e.type == "dwell" else None,
                verified=verified,
            )
        )
    return {"accepted": accepted}
