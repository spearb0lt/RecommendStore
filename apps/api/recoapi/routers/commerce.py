"""Cart, wishlist and orders. The checkout is a demonstration: no payment data is collected."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select

from recoapi import schemas as S
from recoapi.deps import Db, Me, State, rate_limit
from recoapi.models import BundleOffer, CartLine, Order, WishlistItem
from recoapi.services import commerce, events

router = APIRouter(prefix="/v1", tags=["commerce"], dependencies=[Depends(rate_limit)])


def _cart(db, state, me):
    return commerce.cart_out(state, commerce.price_cart(db, state, me.user))


def _need_item(state, item_id: int) -> None:
    if not state.catalog.valid(item_id):
        raise HTTPException(404, "This product does not exist.")


@router.get("/cart", response_model=S.Cart)
def get_cart(me: Me, db: Db, state: State):
    return _cart(db, state, me)


@router.post("/cart/lines", response_model=S.Cart)
def add_to_cart(body: S.CartAdd, me: Me, db: Db, state: State):
    _need_item(state, body.item_id)
    verified = events.owned_requests(db, me, {body.request_id} if body.request_id else set())
    rid = body.request_id if body.request_id in verified else None
    commerce.add_line(
        db, me.user, body.item_id, body.quantity, request_id=rid, position=body.position if rid else None
    )
    events.log_outcome(
        db,
        state,
        me,
        "add_to_cart",
        body.item_id,
        request_id=rid,
        position=body.position,
        quantity=body.quantity,
        verified=verified,
    )
    return _cart(db, state, me)


@router.patch("/cart/lines/{item_id}", response_model=S.Cart)
def update_line(item_id: int, body: S.CartUpdate, me: Me, db: Db, state: State):
    line = db.get(CartLine, (me.id, item_id))
    if line is None:
        raise HTTPException(404, "That item is not in your cart.")
    if body.quantity == 0:
        db.delete(line)
        events.log_outcome(
            db, state, me, "remove", item_id, request_id=line.source_request_id, position=line.source_position
        )
    else:
        line.quantity = body.quantity
    db.flush()
    return _cart(db, state, me)


@router.delete("/cart/lines/{item_id}", response_model=S.Cart)
def remove_line(item_id: int, me: Me, db: Db, state: State):
    line = db.get(CartLine, (me.id, item_id))
    if line is not None:
        db.delete(line)
        events.log_outcome(
            db, state, me, "remove", item_id, request_id=line.source_request_id, position=line.source_position
        )
        db.flush()
    return _cart(db, state, me)


@router.post("/cart/bundle", response_model=S.Cart)
def add_bundle(body: S.CartBundleAdd, me: Me, db: Db, state: State):
    offer = db.get(BundleOffer, body.bundle_id)
    if offer is None:
        raise HTTPException(404, "This bundle is no longer available.")
    verified = events.owned_requests(db, me, {body.request_id} if body.request_id else set())
    rid = body.request_id if body.request_id in verified else None
    for item_id in (offer.anchor_item_id, *offer.addon_item_ids):
        _need_item(state, item_id)
        existing = db.get(CartLine, (me.id, item_id))
        if existing is None:
            commerce.add_line(db, me.user, item_id, 1, request_id=rid, bundle_id=offer.bundle_id)
            events.log_outcome(
                db, state, me, "add_to_cart", item_id, request_id=rid, quantity=1, verified=verified
            )
        else:
            existing.bundle_id = offer.bundle_id  # already in the cart: it now counts toward the bundle
    db.flush()
    return _cart(db, state, me)


@router.post("/cart/coupon", response_model=S.Cart)
def apply_coupon(body: S.CouponApply, me: Me, db: Db, state: State):
    code = body.code.strip().upper()
    if code not in commerce.COUPONS:
        raise HTTPException(400, "That code is not valid. Try WELCOME10 or FREESHIP.")
    me.user.coupon = code
    db.flush()
    return _cart(db, state, me)


@router.delete("/cart/coupon", response_model=S.Cart)
def remove_coupon(me: Me, db: Db, state: State):
    me.user.coupon = None
    db.flush()
    return _cart(db, state, me)


# ------------------------------------------------------------------ wishlist


def _wishlist(db, state, me):
    ids = db.scalars(
        select(WishlistItem.item_id)
        .where(WishlistItem.user_id == me.id)
        .order_by(WishlistItem.added_at.desc())
    ).all()
    return {"items": state.catalog.cards([i for i in ids if state.catalog.valid(i)])}


@router.get("/wishlist", response_model=S.Wishlist)
def get_wishlist(me: Me, db: Db, state: State):
    return _wishlist(db, state, me)


@router.post("/wishlist", response_model=S.Wishlist)
def add_wishlist(body: S.WishlistAdd, me: Me, db: Db, state: State):
    _need_item(state, body.item_id)
    if db.get(WishlistItem, (me.id, body.item_id)) is None:
        verified = events.owned_requests(db, me, {body.request_id} if body.request_id else set())
        rid = body.request_id if body.request_id in verified else None
        db.add(
            WishlistItem(
                user_id=me.id,
                item_id=body.item_id,
                source_request_id=rid,
                source_position=body.position if rid else None,
            )
        )
        events.log_outcome(
            db, state, me, "wishlist", body.item_id, request_id=rid, position=body.position, verified=verified
        )
        db.flush()
    return _wishlist(db, state, me)


@router.delete("/wishlist/{item_id}", response_model=S.Wishlist)
def remove_wishlist(item_id: int, me: Me, db: Db, state: State):
    row = db.get(WishlistItem, (me.id, item_id))
    if row is not None:
        db.delete(row)
        db.flush()
    return _wishlist(db, state, me)


# ------------------------------------------------------------------ orders


@router.post("/orders", response_model=S.Order)
def create_order(body: S.OrderCreate, me: Me, db: Db, state: State):
    if not commerce.cart_lines(db, me.user):
        raise HTTPException(400, "Your cart is empty.")
    order, cart = commerce.place_order(db, state, me.user, body.address.model_dump(), body.delivery)
    for p in cart.lines:
        events.log_outcome(
            db, state, me, "purchase", p.item_id, request_id=p.source_request_id, position=p.source_position,
            quantity=p.quantity, revenue_cents=p.line_cents - p.discount_cents,
        )  # fmt: skip
    db.flush()
    return commerce.order_out(state, order)


@router.get("/orders", response_model=S.OrderList)
def list_orders(me: Me, db: Db, state: State):
    rows = db.scalars(
        select(Order)
        .where(Order.user_id == me.id)
        .order_by(Order.created_at.desc(), Order.id.desc())
        .limit(50)
    ).all()
    return {"orders": [commerce.order_out(state, o) for o in rows]}


@router.get("/orders/{order_id}", response_model=S.Order)
def get_order(order_id: int, me: Me, db: Db, state: State):
    order = db.get(Order, order_id)
    if order is None or order.user_id != me.id:
        raise HTTPException(404, "Order not found.")
    return commerce.order_out(state, order)
