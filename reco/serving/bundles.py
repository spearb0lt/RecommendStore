"""Bundle offers: an anchor product plus complements, sold together at a demo discount.

The add-ons come from a normal recommendation request (so they are sampled and logged with
propensities like any other slate). This module only groups them and prices the group.

The discount is demo pricing, stated as such wherever a bundle is shown. Stage 6 replaces the fixed
rule with a bandit that learns which discount level converts.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from reco.models.base import HistoryBatch
from reco.serving.catalog import Catalog
from reco.serving.engine import Engine, Slate

DISCOUNT_BY_SIZE = {2: 5.0, 3: 8.0}  # bundle size (anchor included) -> percent off
MAX_ADDONS = 2
ADDON_PRICE_CEILING = 1.5  # the add-ons together cost at most this multiple of the anchor's price
EVIDENCE_MODEL = "copurchase"  # "bought together" is claimed only for pairs this model attests


def pick_addons(
    candidates: Sequence[int],
    leaf: np.ndarray,
    price: np.ndarray,
    anchor: int,
    max_addons: int = MAX_ADDONS,
    ceiling: float | None = ADDON_PRICE_CEILING,
) -> list[int]:
    """Choose a bundle's add-ons from candidates listed best first.

    An add-on is a different product type from the anchor and from every add-on already chosen
    (leaf category), and the add-ons together stay within `ceiling` times the anchor's price, so a
    bundle is the anchor plus accessories and not a second large purchase. `ceiling=None` switches
    the price rule off. Used by the storefront and by the offline bundle evaluation.
    """
    taken: list[int] = []
    types = {int(leaf[anchor])}
    budget = float("inf") if ceiling is None else float(ceiling) * float(price[anchor])
    spent = 0.0
    for c in candidates:
        c = int(c)
        if len(taken) >= max_addons:
            break
        if c == anchor or c in taken or int(leaf[c]) in types:
            continue
        cost = float(price[c])
        if spent + cost > budget:
            continue
        taken.append(c)
        types.add(int(leaf[c]))
        spent += cost
    return taken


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

    Each add-on is attached to the anchor it complements most according to the co-purchase model
    (the policy's first retriever when that model is not loaded). An add-on with no such evidence
    for any anchor is left out, so a bundle never claims "bought together" without data. Inside a
    group, `pick_addons` keeps distinct product types within the price ceiling.
    """
    catalog = engine.catalog
    anchors = [a for a in dict.fromkeys(anchors) if catalog.valid(a)]
    addons = [i for i in slate.items if i not in anchors]
    if not anchors or not addons:
        return []
    model = engine.model(EVIDENCE_MODEL)
    if model is None and slate.policy.retrievers:
        model = engine.model(slate.policy.retrievers[0].model)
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
    offers = []
    for a, items in groups.items():
        chosen = pick_addons(items, catalog.cat, catalog.price, a)
        if chosen:
            offers.append(price_bundle(catalog, a, tuple(chosen)))
    offers.sort(key=lambda o: -o.savings_cents)
    return offers[:max_bundles]
