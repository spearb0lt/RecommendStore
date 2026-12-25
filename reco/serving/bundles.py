"""Bundle offers: an anchor product plus complements, sold together at a demo discount.

The add-ons come from a normal recommendation request (so they are sampled and logged with
propensities like any other slate). This module only groups them and prices the group.

The discount is demo pricing, stated as such wherever a bundle is shown. Stage 6 replaces the fixed
rule with a bandit that learns which discount level converts.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from reco.models.base import HistoryBatch
from reco.serving.catalog import Catalog
from reco.serving.engine import Engine, Slate

DISCOUNT_BY_SIZE = {2: 5.0, 3: 8.0}  # bundle size (anchor included) -> percent off
MAX_ADDONS = 2


@dataclass(frozen=True)
class BundleOffer:
    bundle_id: str
    anchor: int
    addons: tuple[int, ...]
    discount_pct: float
    list_cents: int
    bundle_cents: int

    @property
    def items(self) -> tuple[int, ...]:
        return (self.anchor, *self.addons)

    @property
    def savings_cents(self) -> int:
        return self.list_cents - self.bundle_cents


def bundle_id(anchor: int, addons: tuple[int, ...], discount_pct: float) -> str:
    key = f"{anchor}|{','.join(str(i) for i in sorted(addons))}|{discount_pct:.2f}"
    return "b" + hashlib.blake2b(key.encode(), digest_size=8).hexdigest()


def price_bundle(
    catalog: Catalog, anchor: int, addons: tuple[int, ...], discount_pct: float | None = None
) -> BundleOffer:
    size = 1 + len(addons)
    pct = (
        DISCOUNT_BY_SIZE.get(size, max(DISCOUNT_BY_SIZE.values()))
        if discount_pct is None
        else float(discount_pct)
    )
    list_cents = catalog.price_cents(anchor) + sum(catalog.price_cents(i) for i in addons)
    bundle_cents = round(list_cents * (100.0 - pct) / 100.0)
    return BundleOffer(
        bundle_id(anchor, addons, pct),
        int(anchor),
        tuple(int(i) for i in addons),
        pct,
        list_cents,
        bundle_cents,
    )


def split_discount(catalog: Catalog, offer: BundleOffer) -> dict[int, int]:
    """Share the bundle's saving across its items in proportion to price. The cents always add up."""
    items = list(offer.items)
    prices = [catalog.price_cents(i) for i in items]
    total = sum(prices)
    saving = offer.savings_cents
    if total <= 0 or saving <= 0:
        return dict.fromkeys(items, 0)
    shares = [saving * p // total for p in prices]
    left = saving - sum(shares)
    for j in sorted(range(len(items)), key=lambda j: -prices[j]):
        if left <= 0:
            break
        shares[j] += 1
        left -= 1
    return dict(zip(items, shares, strict=True))


def bundles_from_slate(
    engine: Engine, slate: Slate, anchors: list[int], max_bundles: int = 2
) -> list[BundleOffer]:
    """Group a complement slate into bundles.

    Each add-on is attached to the anchor it complements most, according to the serving policy's
    first retriever (the co-purchase model in the default policy). An add-on with no co-purchase
    evidence for any anchor is left out, so a bundle never claims "bought together" without data.
    """
    catalog = engine.catalog
    anchors = [a for a in dict.fromkeys(anchors) if catalog.valid(a)]
    addons = [i for i in slate.items if i not in anchors]
    if not anchors or not addons:
        return []
    model = engine.model(slate.policy.retrievers[0].model) if slate.policy.retrievers else None
    if model is None or not model.uses_history:
        # A popularity scorer gives every item a positive score whatever the anchor is, which is
        # not evidence that two items go together. This happens when the slate is a fallback.
        return []
    batch = HistoryBatch(items=[np.asarray([a], dtype=np.int32) for a in anchors])
    pair = model.score(batch)[:, addons]  # [anchors, addons]
    groups: dict[int, list[int]] = {}
    for j, addon in enumerate(addons):
        col = pair[:, j]
        if not np.isfinite(col).any() or float(col.max()) <= 0:
            continue  # no evidence that it goes with any anchor: not a "bought together" item
        groups.setdefault(anchors[int(np.argmax(col))], []).append(addon)
    offers = [price_bundle(catalog, a, tuple(items[:MAX_ADDONS])) for a, items in groups.items() if items]
    offers.sort(key=lambda o: -o.savings_cents)
    return offers[:max_bundles]
