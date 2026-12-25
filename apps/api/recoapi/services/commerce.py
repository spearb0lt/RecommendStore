"""Cart pricing and orders. All arithmetic is in integer cents; dollars appear only at the API edge."""

from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from reco.serving.bundles import price_bundle, split_discount
from recoapi.db import insert_ignore
from recoapi.models import BundleOffer, CartLine, Order, OrderLine, User
from recoapi.state import AppState

COUPONS: dict[str, dict[str, Any]] = {
    "WELCOME10": {"kind": "percent", "value": 10, "note": "10% off your order (demo coupon)."},
    "FREESHIP": {"kind": "free_shipping", "value": 0, "note": "Free standard shipping (demo coupon)."},
}


@dataclass
class PricedLine:
    item_id: int
    quantity: int
    unit_cents: int
    line_cents: int
    bundle_id: str | None = None
    discount_cents: int = 0  # bundle discount attributed to this line
    source_request_id: str | None = None
    source_position: int | None = None


@dataclass
class PricedCart:
    lines: list[PricedLine] = field(default_factory=list)
    subtotal_cents: int = 0
    bundle_discount_cents: int = 0
    coupon_discount_cents: int = 0
    shipping_cents: int = 0
    coupon: str | None = None
    coupon_note: str | None = None
    threshold_cents: int = 0

    @property
    def discount_cents(self) -> int:
        return self.bundle_discount_cents + self.coupon_discount_cents

    @property
    def merchandise_cents(self) -> int:
        return self.subtotal_cents - self.discount_cents

    @property
    def total_cents(self) -> int:
        return self.merchandise_cents + self.shipping_cents

    @property
    def free_shipping_remaining_cents(self) -> int:
        if not self.lines or self.shipping_cents == 0:
            return 0
        return max(0, self.threshold_cents - self.merchandise_cents)

    @property
    def item_count(self) -> int:
        return sum(line.quantity for line in self.lines)


def cart_lines(db: Session, user: User) -> list[CartLine]:
    return list(
        db.scalars(
            select(CartLine).where(CartLine.user_id == user.id).order_by(CartLine.added_at, CartLine.item_id)
        )
    )


def price_cart(db: Session, state: AppState, user: User, delivery: str = "standard") -> PricedCart:
    s = state.settings
    catalog = state.catalog
    lines = [line for line in cart_lines(db, user) if catalog.valid(line.item_id)]
    priced = [
        PricedLine(
            item_id=line.item_id,
            quantity=line.quantity,
            unit_cents=catalog.price_cents(line.item_id),
            line_cents=catalog.price_cents(line.item_id) * line.quantity,
            bundle_id=line.bundle_id,
            source_request_id=line.source_request_id,
            source_position=line.source_position,
        )
        for line in lines
    ]
    cart = PricedCart(lines=priced, threshold_cents=s.free_shipping_cents)
    cart.subtotal_cents = sum(p.line_cents for p in priced)

    # a bundle discount holds only while every item of the bundle is still in the cart
    by_bundle: dict[str, list[PricedLine]] = {}
    for p in priced:
        if p.bundle_id:
            by_bundle.setdefault(p.bundle_id, []).append(p)
    for bid, members in by_bundle.items():
        offer_row = db.get(BundleOffer, bid)
        if offer_row is None:
            continue
        needed = {offer_row.anchor_item_id, *offer_row.addon_item_ids}
        if {m.item_id for m in members} != needed:
            continue
        offer = price_bundle(
            catalog, offer_row.anchor_item_id, tuple(offer_row.addon_item_ids), offer_row.discount_pct
        )
        shares = split_discount(catalog, offer)
        for m in members:
            m.discount_cents = shares.get(m.item_id, 0)  # applies to one unit of each item
    cart.bundle_discount_cents = sum(p.discount_cents for p in priced)

    code = (user.coupon or "").upper() or None
    rule = COUPONS.get(code) if code else None
    free_ship = False
    if rule:
        cart.coupon, cart.coupon_note = code, rule["note"]
        if rule["kind"] == "percent":
            cart.coupon_discount_cents = round(
                (cart.subtotal_cents - cart.bundle_discount_cents) * rule["value"] / 100
            )
        elif rule["kind"] == "free_shipping":
            free_ship = True

    if not priced:
        cart.shipping_cents = 0
    elif delivery == "express":
        cart.shipping_cents = s.shipping_express_cents
    elif free_ship or cart.merchandise_cents >= s.free_shipping_cents:
        cart.shipping_cents = 0
    else:
        cart.shipping_cents = s.shipping_standard_cents
    return cart


def dollars(cents: int) -> float:
    return round(cents / 100.0, 2)


def cart_out(state: AppState, cart: PricedCart) -> dict[str, Any]:
    return {
        "lines": [
            {
                "item": state.catalog.card(p.item_id),
                "quantity": p.quantity,
                "line_total": dollars(p.line_cents),
                "bundle_id": p.bundle_id,
                "discount": dollars(p.discount_cents),
            }
            for p in cart.lines
        ],
        "item_count": cart.item_count,
        "subtotal": dollars(cart.subtotal_cents),
        "discount": dollars(cart.discount_cents),
        "shipping": dollars(cart.shipping_cents),
        "total": dollars(cart.total_cents),
        "free_shipping_threshold": dollars(cart.threshold_cents),
        "free_shipping_remaining": dollars(cart.free_shipping_remaining_cents),
        "coupon": cart.coupon,
        "coupon_note": cart.coupon_note,
    }


def add_line(
    db: Session,
    user: User,
    item_id: int,
    quantity: int,
    *,
    request_id: str | None = None,
    position: int | None = None,
    bundle_id: str | None = None,
) -> CartLine:
    line = db.get(CartLine, (user.id, item_id))
    if line is None:
        # two taps on "add to cart" arrive as two requests: both may find no line
        insert_ignore(
            db,
            CartLine,
            {"user_id": user.id, "item_id": item_id, "quantity": 0, "added_at": datetime.now(UTC)},
        )
        line = db.get(CartLine, (user.id, item_id))
    line.quantity = min(99, line.quantity + quantity)
    if request_id and not line.source_request_id:
        line.source_request_id, line.source_position = request_id, position
    if bundle_id:
        line.bundle_id = bundle_id
    db.flush()
    return line


def order_number() -> str:
    return f"RS-{datetime.now(UTC):%y%m%d}-{secrets.token_hex(3).upper()}"


def place_order(
    db: Session, state: AppState, user: User, address: dict[str, str], delivery: str
) -> tuple[Order, PricedCart]:
    cart = price_cart(db, state, user, delivery=delivery)
    order = Order(
        user_id=user.id,
        number=order_number(),
        subtotal_cents=cart.subtotal_cents,
        discount_cents=cart.discount_cents,
        shipping_cents=cart.shipping_cents,
        total_cents=cart.total_cents,
        address=address,
        delivery=delivery,
        coupon=cart.coupon,
    )
    order.lines = [
        OrderLine(
            item_id=p.item_id,
            quantity=p.quantity,
            unit_price_cents=p.unit_cents,
            discount_cents=p.discount_cents,
            bundle_id=p.bundle_id if p.discount_cents else None,
            source_request_id=p.source_request_id,
            source_position=p.source_position,
        )
        for p in cart.lines
    ]
    db.add(order)
    for line in cart_lines(db, user):
        db.delete(line)
    user.coupon = None
    db.flush()
    return order, cart


def order_out(state: AppState, order: Order) -> dict[str, Any]:
    created = order.created_at if order.created_at.tzinfo else order.created_at.replace(tzinfo=UTC)
    return {
        "id": order.id,
        "number": order.number,
        "created_at": created,
        "status": "placed",
        "lines": [
            {
                "item": state.catalog.card(line.item_id),
                "quantity": line.quantity,
                "unit_price": dollars(line.unit_price_cents),
                "discount": dollars(line.discount_cents),
                "bundle_id": line.bundle_id,
            }
            for line in order.lines
            if state.catalog.valid(line.item_id)
        ],
        "subtotal": dollars(order.subtotal_cents),
        "discount": dollars(order.discount_cents),
        "shipping": dollars(order.shipping_cents),
        "total": dollars(order.total_cents),
        "address": order.address,
        "delivery": order.delivery,
    }
