"""Catalog browsing and search. Tiles, filters, facets and search run on the in-memory catalog; the
product page reads its long text from Postgres."""

from __future__ import annotations

import hashlib
from typing import Annotated, Any

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy import func, select

from reco.serving.catalog import Filters
from recoapi import schemas as S
from recoapi.deps import Db, Me, State, rate_limit
from recoapi.models import CartLine, Item, Review, WishlistItem
from recoapi.services import recs

router = APIRouter(prefix="/v1", tags=["catalog"], dependencies=[Depends(rate_limit)])

PageSize = Annotated[int, Query(ge=1, le=60)]
Page = Annotated[int, Query(ge=1, le=10_000)]


def _filters(
    dept: str | None = None,
    category_id: int | None = None,
    brand: Annotated[list[str] | None, Query()] = None,
    min_price: Annotated[float | None, Query(ge=0)] = None,
    max_price: Annotated[float | None, Query(ge=0)] = None,
    min_rating: Annotated[float | None, Query(ge=0, le=5)] = None,
) -> Filters:
    return Filters(
        dept=dept,
        category_id=category_id,
        brands=tuple(brand or ()),
        min_price=min_price,
        max_price=max_price,
        min_rating=min_rating,
    )


def _key(f: Filters, extra: str = "") -> str:
    raw = f"{f.dept}|{f.category_id}|{sorted(f.brands)}|{f.min_price}|{f.max_price}|{f.min_rating}|{extra}"
    return hashlib.blake2b(raw.encode(), digest_size=8).hexdigest()


@router.get("/departments", response_model=list[S.DepartmentOut])
def departments(state: State):
    return state.catalog.department_summary()


@router.get("/categories", response_model=list[S.CategoryNode])
def categories(state: State, dept: str | None = None):
    if dept is not None and dept not in state.catalog.depts:
        raise HTTPException(404, "Unknown department.")
    return state.catalog.category_tree(dept)


@router.get("/items", response_model=S.ItemPage)
def list_items(
    me: Me,
    db: Db,
    state: State,
    f: Annotated[Filters, Depends(_filters)],
    sort: S.SortKey = "recommended",
    page: Page = 1,
    page_size: PageSize = 24,
    facets: bool = False,
):
    cat = state.catalog
    if f.dept is not None and f.dept not in cat.depts:
        raise HTTPException(404, "Unknown department.")
    ids = cat.sort_ids(np.flatnonzero(cat.mask(f)), "popular")
    out: dict[str, Any] = {"total": len(ids), "page": page, "page_size": page_size}
    if sort == "recommended":
        page_ids, attribution = recs.serve_listing(
            db, state, me, "listing_recommended", ids, prior=None, page=page, page_size=page_size, key=_key(f)
        )
        out.update(attribution or {})
    else:
        ordered = cat.sort_ids(ids, sort)
        page_ids = [int(i) for i in ordered[(page - 1) * page_size : page * page_size]]
    out["items"] = cat.cards(page_ids)
    if facets:
        out["facets"] = cat.facets(f)
    return out


@router.get("/search", response_model=S.ItemPage)
def search(
    me: Me,
    db: Db,
    state: State,
    f: Annotated[Filters, Depends(_filters)],
    q: Annotated[str, Query(max_length=200)] = "",
    sort: S.SortKey = "recommended",
    page: Page = 1,
    page_size: PageSize = 24,
    facets: bool = False,
):
    cat = state.catalog
    query = q.strip()
    hits = cat.search(query)
    hit_mask = np.zeros(cat.n_items, dtype=bool)
    hit_mask[hits.ids] = True
    keep = cat.mask(f)[hits.ids]
    ids, scores = hits.ids[keep], hits.scores[keep]
    out: dict[str, Any] = {
        "total": len(ids), "page": page, "page_size": page_size, "query": query, "corrected_query": hits.corrected_query,
    }  # fmt: skip
    if sort == "recommended":
        page_ids, attribution = recs.serve_listing(
            db,
            state,
            me,
            "search_rerank",
            ids,
            prior=scores,
            page=page,
            page_size=page_size,
            key=_key(f, query.lower()),
            query=query,
        )
        out.update(attribution or {})
    else:
        ordered = cat.sort_ids(ids, sort)
        page_ids = [int(i) for i in ordered[(page - 1) * page_size : page * page_size]]
    out["items"] = cat.cards(page_ids)
    if facets:
        out["facets"] = cat.facets(f, base=hit_mask)
    return out


@router.get("/search/suggest", response_model=S.SuggestResponse)
def suggest(state: State, q: Annotated[str, Query(max_length=80)] = ""):
    return {"suggestions": state.catalog.suggest(q)}


@router.get("/items/{item_id}", response_model=S.ItemDetail)
def item_detail(item_id: int, me: Me, db: Db, state: State):
    cat = state.catalog
    if not cat.valid(item_id):
        raise HTTPException(404, "This product does not exist.")
    row = db.get(Item, item_id)
    card = cat.card(item_id)
    in_wishlist = db.get(WishlistItem, (me.id, item_id)) is not None
    line = db.get(CartLine, (me.id, item_id))
    if row is None:
        # the catalog table has not been loaded: serve what the in-memory catalog knows
        images = [{"large": card["image"], "hires": card["image"]}] if card["image"] else []
        extra = {"images": images, "features": [], "description": "", "details": {}, "rating_histogram": {}}
    else:
        extra = {
            "images": row.images or [{"large": row.image_large, "hires": row.image_hires}],
            "features": row.features or [],
            "description": row.description or "",
            "details": {str(k): str(v) for k, v in (row.details or {}).items()},
            "rating_histogram": {str(k): int(v) for k, v in (row.rating_histogram or {}).items()},
        }
    return {**card, **extra, "in_wishlist": in_wishlist, "cart_quantity": line.quantity if line else 0}


def _main_photo(row: Item | None, card: dict[str, Any]) -> str | None:
    """The photo the product page opens on: the first gallery image, high resolution if it has one."""
    if row is not None:
        images = row.images or [{"large": row.image_large, "hires": row.image_hires}]
        if images:
            return images[0].get("hires") or images[0].get("large") or card["image"] or None
    return card["image"] or None


@router.get("/items/{item_id}/summary", response_model=S.ItemSummary)
def item_summary(item_id: int, response: Response, db: Db, state: State):
    """Title and main photo of a product, for the page shell the web server renders.

    It takes no visitor and creates none: the web server calls it while it builds the page, before
    the browser has a session, to name the page and to tell the browser which photo to fetch first.
    The answer is the same for everyone, so it may be cached.
    """
    cat = state.catalog
    if not cat.valid(item_id):
        raise HTTPException(404, "This product does not exist.")
    card = cat.card(item_id)
    response.headers["cache-control"] = "public, max-age=300"
    return {
        "id": card["id"],
        "title": card["title"],
        "brand": card["brand"],
        "dept_name": card["dept_name"],
        "image": _main_photo(db.get(Item, item_id), card),
    }


@router.get("/items/{item_id}/reviews", response_model=S.ReviewPage)
def item_reviews(
    item_id: int, db: Db, state: State, page: Page = 1, page_size: Annotated[int, Query(ge=1, le=50)] = 10
):
    if not state.catalog.valid(item_id):
        raise HTTPException(404, "This product does not exist.")
    if state.reviews_loaded is None:
        state.reviews_loaded = db.scalar(select(Review.id).limit(1)) is not None
    if not state.reviews_loaded:
        return {
            "reviews": [], "total": 0, "page": page, "page_size": page_size,
            "note": "Review text has not been loaded for this catalog. Ratings and counts come from the product metadata.",
        }  # fmt: skip
    total = db.scalar(select(func.count()).select_from(Review).where(Review.item_id == item_id)) or 0
    rows = db.scalars(
        select(Review).where(Review.item_id == item_id).order_by(Review.helpful_votes.desc(), Review.created_at.desc(), Review.id)
        .offset((page - 1) * page_size).limit(page_size)
    ).all()  # fmt: skip
    return {
        "reviews": [
            {
                "id": r.id,
                "rating": r.rating,
                "title": r.title,
                "text": r.text,
                "author": f"Shopper {r.dataset_user_id[-4:].upper()}" if r.dataset_user_id else "Shopper",
                "created_at": r.created_at,
                "verified": r.verified,
            }
            for r in rows
        ],
        "total": int(total),
        "page": page,
        "page_size": page_size,
        "note": None,
    }
