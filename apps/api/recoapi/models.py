"""Relational schema (PLAN.md section 11). Portable between Postgres (production) and SQLite (tests)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from recoapi.db import Base

Json = JSON().with_variant(JSONB(), "postgresql")
BigIntPk = BigInteger().with_variant(Integer(), "sqlite")  # SQLite autoincrements INTEGER primary keys only


def now() -> datetime:
    return datetime.now(UTC)


def TZDateTime() -> DateTime:
    """A timezone-aware timestamp column type."""
    return DateTime(timezone=True)


# ------------------------------------------------------------------ catalog (loaded from the dataset)


class Category(Base):
    __tablename__ = "categories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    parent_id: Mapped[int | None] = mapped_column(ForeignKey("categories.id"), nullable=True, index=True)
    name: Mapped[str] = mapped_column(String(200))
    level: Mapped[int] = mapped_column(Integer)
    dept: Mapped[str] = mapped_column(String(32), index=True)
    path: Mapped[str] = mapped_column(Text)


class Item(Base):
    __tablename__ = "items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    parent_asin: Mapped[str] = mapped_column(String(20), unique=True)
    title: Mapped[str] = mapped_column(Text)
    brand: Mapped[str] = mapped_column(String(200), default="")
    dept: Mapped[str] = mapped_column(String(32), index=True)
    category_id: Mapped[int] = mapped_column(ForeignKey("categories.id"), index=True)
    category_path: Mapped[list[str]] = mapped_column(Json)
    price: Mapped[float] = mapped_column(Float)
    rating_avg: Mapped[float | None] = mapped_column(Float, nullable=True)
    rating_count: Mapped[int] = mapped_column(Integer, default=0)
    image_large: Mapped[str] = mapped_column(Text)
    image_hires: Mapped[str] = mapped_column(Text)
    images: Mapped[list[dict[str, str]]] = mapped_column(Json)
    features: Mapped[list[str]] = mapped_column(Json)
    description: Mapped[str] = mapped_column(Text, default="")
    details: Mapped[dict[str, str]] = mapped_column(Json)
    rating_histogram: Mapped[dict[str, int]] = mapped_column(Json)
    first_seen_at: Mapped[datetime | None] = mapped_column(TZDateTime(), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)


class Review(Base):
    __tablename__ = "reviews"

    id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id", ondelete="CASCADE"), index=True)
    dataset_user_id: Mapped[str] = mapped_column(String(64), default="")
    rating: Mapped[float] = mapped_column(Float)
    title: Mapped[str] = mapped_column(Text, default="")
    text: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(TZDateTime())
    verified: Mapped[bool] = mapped_column(Boolean, default=False)
    helpful_votes: Mapped[int] = mapped_column(Integer, default=0)


# ------------------------------------------------------------------ visitors and their state


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    kind: Mapped[str] = mapped_column(String(16), default="anonymous")  # anonymous | account
    email: Mapped[str | None] = mapped_column(String(254), unique=True, nullable=True)
    password_hash: Mapped[str | None] = mapped_column(String(255), nullable=True)
    name: Mapped[str] = mapped_column(String(80), default="")
    persona_id: Mapped[int | None] = mapped_column(Integer, nullable=True)  # dataset user being "shopped as"
    lab: Mapped[dict[str, Any]] = mapped_column(Json, default=dict)
    coupon: Mapped[str | None] = mapped_column(String(32), nullable=True)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(TZDateTime(), default=now)
    last_seen_at: Mapped[datetime] = mapped_column(TZDateTime(), default=now)

    cart_lines: Mapped[list[CartLine]] = relationship(
        back_populates="user", cascade="all, delete-orphan", order_by="CartLine.added_at"
    )


class CartLine(Base):
    __tablename__ = "cart_lines"

    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id"), primary_key=True)
    quantity: Mapped[int] = mapped_column(Integer, default=1)
    added_at: Mapped[datetime] = mapped_column(TZDateTime(), default=now)
    source_request_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    source_position: Mapped[int | None] = mapped_column(Integer, nullable=True)
    bundle_id: Mapped[str | None] = mapped_column(String(20), nullable=True)

    user: Mapped[User] = relationship(back_populates="cart_lines")


class WishlistItem(Base):
    __tablename__ = "wishlist_items"

    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id"), primary_key=True)
    added_at: Mapped[datetime] = mapped_column(TZDateTime(), default=now)
    source_request_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    source_position: Mapped[int | None] = mapped_column(Integer, nullable=True)


class Order(Base):
    __tablename__ = "orders"

    id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    number: Mapped[str] = mapped_column(String(24), unique=True)
    created_at: Mapped[datetime] = mapped_column(TZDateTime(), default=now)
    status: Mapped[str] = mapped_column(String(16), default="placed")
    subtotal_cents: Mapped[int] = mapped_column(Integer)
    discount_cents: Mapped[int] = mapped_column(Integer)
    shipping_cents: Mapped[int] = mapped_column(Integer)
    total_cents: Mapped[int] = mapped_column(Integer)
    address: Mapped[dict[str, str]] = mapped_column(Json)
    delivery: Mapped[str] = mapped_column(String(16))
    coupon: Mapped[str | None] = mapped_column(String(32), nullable=True)

    lines: Mapped[list[OrderLine]] = relationship(
        back_populates="order", cascade="all, delete-orphan", order_by="OrderLine.id"
    )


class OrderLine(Base):
    __tablename__ = "order_lines"

    id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id", ondelete="CASCADE"), index=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id"))
    quantity: Mapped[int] = mapped_column(Integer)
    unit_price_cents: Mapped[int] = mapped_column(Integer)
    discount_cents: Mapped[int] = mapped_column(Integer, default=0)
    bundle_id: Mapped[str | None] = mapped_column(String(20), nullable=True)
    source_request_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    source_position: Mapped[int | None] = mapped_column(Integer, nullable=True)

    order: Mapped[Order] = relationship(back_populates="lines")


class BundleOffer(Base):
    """A bundle that was shown to someone. Adding a bundle to a cart must name one of these."""

    __tablename__ = "bundles"

    bundle_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    anchor_item_id: Mapped[int] = mapped_column(ForeignKey("items.id"))
    addon_item_ids: Mapped[list[int]] = mapped_column(Json)
    discount_pct: Mapped[float] = mapped_column(Float)
    request_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(TZDateTime(), default=now)


# ------------------------------------------------------------------ policies, experiments, bandits


class PolicyRow(Base):
    """A snapshot of every policy configuration that has served, so a logged decision can be reproduced."""

    __tablename__ = "policies"
    __table_args__ = (UniqueConstraint("policy_id", "config_hash"),)

    id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    policy_id: Mapped[str] = mapped_column(String(64), index=True)
    name: Mapped[str] = mapped_column(String(120))
    version: Mapped[str] = mapped_column(String(32))
    config_hash: Mapped[str] = mapped_column(String(32))
    config: Mapped[dict[str, Any]] = mapped_column(Json)
    status: Mapped[str] = mapped_column(String(16), default="active")
    created_at: Mapped[datetime] = mapped_column(TZDateTime(), default=now)


class Experiment(Base):
    __tablename__ = "experiments"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(160))
    surface: Mapped[str] = mapped_column(String(40))
    kind: Mapped[str] = mapped_column(String(16), default="ab")  # ab | interleave
    variants: Mapped[list[dict[str, Any]]] = mapped_column(Json)  # [{name, policy_id, weight}]
    status: Mapped[str] = mapped_column(String(16), default="draft")  # draft | running | stopped
    salt: Mapped[str] = mapped_column(String(32), default="")
    primary_metric: Mapped[str] = mapped_column(String(40), default="ctr")
    created_at: Mapped[datetime] = mapped_column(TZDateTime(), default=now)
    started_at: Mapped[datetime | None] = mapped_column(TZDateTime(), nullable=True)
    stopped_at: Mapped[datetime | None] = mapped_column(TZDateTime(), nullable=True)


class Assignment(Base):
    """First exposure of a visitor to an experiment variant (the exposure log)."""

    __tablename__ = "assignments"

    experiment_id: Mapped[str] = mapped_column(
        ForeignKey("experiments.id", ondelete="CASCADE"), primary_key=True
    )
    visitor_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    variant: Mapped[str] = mapped_column(String(40))
    assigned_at: Mapped[datetime] = mapped_column(TZDateTime(), default=now)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False)


class BanditState(Base):
    __tablename__ = "bandit_state"

    policy_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    arm: Mapped[str] = mapped_column(String(120), primary_key=True)
    params: Mapped[dict[str, Any]] = mapped_column(Json)
    pulls: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(TZDateTime(), default=now, onupdate=now)


# ------------------------------------------------------------------ event log (append-only)


class Impression(Base):
    """One row per recommendation request: the decision, its context, and the propensity of every slot."""

    __tablename__ = "events_impression"
    __table_args__ = (
        Index("ix_impression_visitor_ts", "visitor_id", "ts"),
        Index("ix_impression_surface_ts", "surface", "ts"),
    )

    request_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    ts: Mapped[datetime] = mapped_column(TZDateTime(), default=now)
    visitor_id: Mapped[str] = mapped_column(String(32))
    persona_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    surface: Mapped[str] = mapped_column(String(40))
    page_type: Mapped[str] = mapped_column(String(24), default="")
    anchor_item_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cart_snapshot: Mapped[list[int]] = mapped_column(Json, default=list)
    experiment_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    variant: Mapped[str | None] = mapped_column(String(40), nullable=True)
    interleave_teams: Mapped[dict[str, Any] | None] = mapped_column(Json, nullable=True)
    policy_id: Mapped[str] = mapped_column(String(64), index=True)
    policy_version: Mapped[str] = mapped_column(String(32))
    requested_policy: Mapped[str] = mapped_column(String(64), default="")
    reward_preset: Mapped[str | None] = mapped_column(String(24), nullable=True)
    exploration: Mapped[dict[str, Any]] = mapped_column(Json)
    rng_seed: Mapped[int] = mapped_column(BigInteger)
    context_snapshot: Mapped[dict[str, Any]] = mapped_column(Json)  # seed items, history length, query
    candidates: Mapped[dict[str, Any] | None] = mapped_column(
        Json, nullable=True
    )  # {ids, scores}; sampled on live
    slate: Mapped[list[dict[str, Any]]] = mapped_column(Json)  # [{item, position, score, propensity, price}]
    position_randomized: Mapped[bool] = mapped_column(Boolean, default=False)
    fallback_used: Mapped[bool] = mapped_column(Boolean, default=False)
    is_bot: Mapped[bool] = mapped_column(Boolean, default=False)
    is_internal: Mapped[bool] = mapped_column(Boolean, default=False)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    dataset_version: Mapped[str] = mapped_column(String(32), default="")


class Outcome(Base):
    """What the shopper did. Joined to an impression by request_id and position when it came from a rail."""

    __tablename__ = "events_outcome"
    __table_args__ = (
        Index("ix_outcome_visitor_ts", "visitor_id", "ts"),
        Index("ix_outcome_request", "request_id", "position"),
    )

    id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(TZDateTime(), default=now)
    visitor_id: Mapped[str] = mapped_column(String(32))
    request_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    position: Mapped[int | None] = mapped_column(Integer, nullable=True)
    event_type: Mapped[str] = mapped_column(String(16))
    item_id: Mapped[int] = mapped_column(Integer)
    dwell_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    quantity: Mapped[int | None] = mapped_column(Integer, nullable=True)
    revenue_cents: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_bot: Mapped[bool] = mapped_column(Boolean, default=False)
    is_internal: Mapped[bool] = mapped_column(Boolean, default=False)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False)


class ShadowEvent(Base):
    """What a challenger would have shown for a live request (shadow mode). Never shown to anyone.

    `live_request_id` names the impression the shopper actually got. It is not a foreign key: the
    shadow row is written by a background worker in its own transaction and may land first."""

    __tablename__ = "events_shadow"
    __table_args__ = (
        Index("ix_shadow_surface_ts", "surface", "ts"),
        Index("ix_shadow_live_request", "live_request_id"),
    )

    id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(TZDateTime(), default=now)
    live_request_id: Mapped[str] = mapped_column(String(32))
    surface: Mapped[str] = mapped_column(String(40))
    champion_policy: Mapped[str] = mapped_column(String(64))  # the policy that served the shopper
    challenger_policy: Mapped[str] = mapped_column(String(64))  # the policy named in configs/rollout.yaml
    served_by: Mapped[str] = mapped_column(String(64), default="")  # what scored it (a fallback may)
    slate: Mapped[list[dict[str, Any]]] = mapped_column(Json)  # [{item, position, score, propensity}]
    exploration: Mapped[dict[str, Any]] = mapped_column(Json)
    rng_seed: Mapped[int] = mapped_column(BigInteger, default=0)
    k: Mapped[int] = mapped_column(Integer, default=0)  # length of the slate the shopper saw
    overlap_at_k: Mapped[float | None] = mapped_column(Float, nullable=True)  # shared items / shown items
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    fallback_used: Mapped[bool] = mapped_column(Boolean, default=False)
    error: Mapped[str | None] = mapped_column(String(80), nullable=True)  # exception type, if scoring failed
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False)
