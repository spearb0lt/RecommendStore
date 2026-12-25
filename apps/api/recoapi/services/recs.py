"""Serving a recommendation: build the context, ask the engine, log the decision, shape the response."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from reco.rerank.rules import PRESETS
from reco.serving.bundles import BundleOffer as Offer
from reco.serving.bundles import bundles_from_slate
from reco.serving.engine import EMPTY_NO_CANDIDATES, RecContext, Slate, stable_seed
from reco.serving.policy import SURFACES
from recoapi import metrics
from recoapi.db import insert_ignore
from recoapi.deps import Visitor
from recoapi.models import BundleOffer
from recoapi.services import bandit, commerce, events, experiments, llm, monitors, rollout
from recoapi.services.shopper import Shopper, load_shopper
from recoapi.state import AppState

HOME_RAILS = ("home_for_you", "home_because_viewed", "home_trending", "home_bundles", "home_new")
# How many complements a bundle block asks the engine for, by what the block is anchored on.
BUNDLE_SLATE = {"anchor": 2, "recent": 8}
PAGE_OF = {
    "home": "home", "listing": "listing", "pdp": "product", "atc": "product", "cart": "cart", "checkout": "checkout",
    "wishlist": "wishlist", "order": "order", "search": "search", "empty": "other",
}  # fmt: skip


def lab_of(me: Visitor) -> dict[str, Any]:
    lab = dict(me.user.lab or {})
    return {
        "enabled": bool(lab.get("enabled", False)),
        "inspector": bool(lab.get("inspector", False)),
        "overrides": dict(lab.get("overrides") or {}),
        "reward_preset": lab.get("reward_preset"),
        "llm_mode": lab.get("llm_mode"),
    }


def lab_choices(me: Visitor, surface: str) -> tuple[str | None, str | None, bool]:
    """(policy override, reward preset, trace?) for this visitor and surface. Lab settings apply only
    while the Lab is switched on, so an ordinary shopper always gets the defaults."""
    lab = lab_of(me)
    if not lab["enabled"]:
        return None, None, False
    preset = lab["reward_preset"] if lab["reward_preset"] in PRESETS else None
    return lab["overrides"].get(surface), preset, lab["inspector"]


def _observe(slate: Slate) -> None:
    if not slate.items:
        metrics.REC_EMPTY.labels(slate.surface, slate.empty_reason or EMPTY_NO_CANDIDATES).inc()
        return
    metrics.REC_LATENCY.labels(slate.surface, slate.policy.id).observe(slate.latency_ms / 1000.0)
    metrics.REC_SERVED.labels(slate.surface, slate.policy.id, str(slate.fallback_used).lower()).inc()


def policy_ref(slate: Slate) -> dict[str, str]:
    return {"id": slate.policy.id, "name": slate.policy.name, "version": slate.policy.version}


def bundle_out(state: AppState, offer: Offer) -> dict[str, Any]:
    cat = state.catalog
    names = [cat.cat_name.get(int(cat.cat[i]), "") for i in offer.items]
    title = " + ".join(dict.fromkeys(n for n in names if n)) or "Bundle"
    return {
        "bundle_id": offer.bundle_id,
        "title": title if len(title) <= 80 else "Bought together",
        "anchor": cat.card(offer.anchor),
        "items": cat.cards(offer.addons),
        "list_total": commerce.dollars(offer.list_cents),
        "bundle_total": commerce.dollars(offer.bundle_cents),
        "savings": commerce.dollars(offer.savings_cents),
        "discount_pct": offer.discount_pct,
    }


def rec_response(
    state: AppState,
    slate: Slate,
    bundles: list[Offer] | None = None,
    llm_mode: str = "off",
    anchor_item: int | None = None,
) -> dict[str, Any]:
    cat = state.catalog
    items = [
        {
            "item": cat.card(item),
            "position": pos,
            "trace": slate.traces[pos] if slate.traces is not None else None,
        }
        for pos, item in enumerate(slate.items)
    ]
    out = {
        "request_id": slate.request_id,
        "surface": slate.surface,
        "title": slate.title,
        "subtitle": slate.subtitle,
        "policy": policy_ref(slate),
        "reward_preset": slate.reward_preset,
        "items": items,
        "bundles": [bundle_out(state, o) for o in bundles or []],
        "simulated_training_data": slate.simulated_training_data,
        "latency_ms": round(slate.latency_ms, 2),
    }
    # light and full LLM modes: cached explanations and bundle names; a no-op in off mode
    return llm.decorate(state, slate, out, bundles or [], llm_mode, anchor_item)


def serve(
    db: Session,
    state: AppState,
    me: Visitor,
    surface: str,
    *,
    shopper: Shopper | None = None,
    anchor_item: int | None = None,
    k: int | None = None,
    exclude: set[int] | None = None,
    policy_id: str | None = None,
    log: bool = True,
) -> dict[str, Any]:
    """One rail (or bundle block). Returns the RecResponse payload; an empty `items` means "hide it"."""
    spec = SURFACES[surface]
    shopper = shopper or load_shopper(db, state, me.user)
    override, preset, trace = lab_choices(me, surface)
    # Experiments. An explicit policy (the caller's, or a Lab override) always wins, and a request
    # that is not logged takes no part: both leave `enrolment` empty and the swap off.
    explicit = policy_id or override
    enrolment = experiments.enrol(db, state, me, surface) if log and not explicit else None
    swap = experiments.swap_config(state, surface) if log and not explicit and not trace else None
    # The policy-selection bandit decides only what nobody else has: no explicit policy, no experiment.
    draw = bandit.choose(state, me, surface) if log and not explicit and enrolment is None else None
    # Champion / challenger rollout, last in line: explicit policy > experiment > bandit > canary > default.
    # A shadow copies only requests that end up served by the plain default.
    undecided = log and not explicit and enrolment is None and draw is None
    plan = rollout.plan(state, me, surface) if undecided else None
    monitors.attach(state)  # binds the monitor gauges to this process once; computes nothing here
    shipping_gap = None
    if spec.scope == "shipping_gap":
        shipping_gap = commerce.dollars(commerce.price_cart(db, state, me.user).free_shipping_remaining_cents)
    is_bundle = spec.kind == "bundles"
    ctx = RecContext(
        surface=surface,
        history=shopper.history,
        viewed=shopper.viewed,
        cart=shopper.cart,
        wishlist=shopper.wishlist,
        purchased=shopper.purchased,
        anchor_item=anchor_item,
        exclude=set(exclude or ()),
        k=BUNDLE_SLATE.get(spec.seed, 4) if is_bundle else k,
        policy_id=explicit
        or (enrolment.policy_id if enrolment else None)
        or (draw.arm if draw else None)
        or (plan.policy_id if plan else None),
        reward_preset=preset,
        shipping_gap=shipping_gap,
        trace=trace,
        now_ms=int(datetime.now(UTC).timestamp() * 1000),
        position_swap=swap,
    )
    llm_mode = llm.mode_of(state, me)
    with llm.scope(llm_mode, shopper):  # lets the LLM re-ranker, if the policy lists it, see mode and history
        if enrolment is not None and enrolment.interleave:
            slate = experiments.interleaved_slate(state, ctx, enrolment)
        else:
            slate = rollout.recommend(state, ctx, plan)  # the engine, with a canary's challenger watched
    _observe(slate)
    offers: list[Offer] = []
    if is_bundle and slate.items:
        if spec.seed == "anchor":
            anchors = [anchor_item] if anchor_item is not None else []
        elif spec.seed == "recent":
            anchors = slate.seed_items  # the shopper's latest items, or popular ones for a new visitor
        else:
            anchors = shopper.cart
        offers = bundles_from_slate(
            state.engine, slate, list(anchors), max_bundles=3 if spec.seed == "recent" else 2
        )
        for o in offers:
            # A bundle's id is a hash of its contents, so two visitors can be offered the same bundle in
            # the same moment: the row is written by whichever request gets there first.
            insert_ignore(
                db,
                BundleOffer,
                {
                    "bundle_id": o.bundle_id,
                    "anchor_item_id": o.anchor,
                    "addon_item_ids": list(o.addons),
                    "discount_pct": o.discount_pct,
                    "request_id": slate.request_id,
                },
            )
    if log:
        context: dict[str, Any] = {"history_len": len(shopper.history)}
        if is_bundle:
            context["bundles"] = [o.bundle_id for o in offers]
        if draw is not None:  # the arm and the probability it was drawn with: the bandit's reward join key
            context["bandit"] = draw.to_log()
        if plan is not None and plan.to_log() is not None:  # which side of the canary this visitor is on
            context["rollout"] = plan.to_log()
        events.log_impression(
            db, state, me, slate, page_type=PAGE_OF.get(surface.split("_", 1)[0], "other"), anchor_item=anchor_item, cart=shopper.cart,
            extra_context=context,
            experiment=enrolment.tag if enrolment else None,
        )  # fmt: skip
        rollout.shadow(state, me, ctx, slate, plan)  # queues a copy for the challenger; never waits
    out = rec_response(state, slate, offers, llm_mode=llm_mode, anchor_item=anchor_item)
    if is_bundle:
        out["items"] = out["items"] if offers else []
    return out


def serve_home(db: Session, state: AppState, me: Visitor) -> dict[str, Any]:
    shopper = load_shopper(db, state, me.user)
    rails = []
    shown: set[int] = set()
    for surface in HOME_RAILS:
        # A bundle block is a different kind of offer: an item may be in a rail above and in a bundle,
        # and what the block shows does not use up items for the rails below.
        is_bundle = SURFACES[surface].kind == "bundles"
        rail = serve(db, state, me, surface, shopper=shopper, exclude=None if is_bundle else shown)
        if rail["items"]:
            rails.append(rail)
            if not is_bundle:
                shown.update(r["item"]["id"] for r in rail["items"])
    return {"rails": rails}


def serve_listing(
    db: Session,
    state: AppState,
    me: Visitor,
    surface: str,
    candidates: np.ndarray,
    *,
    prior: np.ndarray | None,
    page: int,
    page_size: int,
    key: str,
    query: str | None = None,
) -> tuple[list[int], dict[str, Any] | None]:
    """A page of a recommender-ordered listing or search. Returns the page's item ids and the fields
    (`request_id`, `policy`) the response must carry so clicks can be attributed."""
    if len(candidates) == 0:
        return [], None
    shopper = load_shopper(db, state, me.user)
    override, preset, _ = lab_choices(me, surface)
    # experiments: a Lab override wins; otherwise the visitor's variant chooses the policy
    enrolment = experiments.enrol(db, state, me, surface) if not override else None
    chosen = override or (enrolment.policy_id if enrolment else None)
    # one order per visitor, filter and day, so going to page 2 does not reshuffle page 1
    seed = stable_seed(me.id, datetime.now(UTC).date().isoformat(), surface, key, chosen, preset)
    ctx = RecContext(
        surface=surface,
        history=shopper.history,
        viewed=shopper.viewed,
        cart=shopper.cart,
        wishlist=shopper.wishlist,
        purchased=shopper.purchased,
        candidates=candidates,
        candidate_prior=prior,
        policy_id=chosen,
        reward_preset=preset,
        seed=seed,
        now_ms=int(datetime.now(UTC).timestamp() * 1000),
    )
    with llm.scope(llm.mode_of(state, me), shopper):
        slate, order, head = state.engine.order_listing(ctx, head=max(48, page_size * 2))
    _observe(slate)
    start = (page - 1) * page_size
    page_ids = [int(i) for i in order[start : start + page_size]]
    if not page_ids:
        return [], None
    # log what was shown on this page: sampled head positions carry their propensity, the tail does not
    prop = {item: p for item, p in zip(slate.items, slate.propensities, strict=True)}
    score = {item: s for item, s in zip(slate.pool_ids, slate.pool_scores, strict=True)}
    page_slate = Slate(**{
        **slate.__dict__,
        "items": page_ids,
        "propensities": [prop.get(i, 1.0) for i in page_ids],
        "scores": [score.get(i, 0.0) for i in page_ids],
        "traces": None,
    })  # fmt: skip
    events.log_impression(
        db, state, me, page_slate, page_type="search" if query else "listing", cart=shopper.cart,
        positions=list(range(start, start + len(page_ids))),
        sampled=[start + j < head for j in range(len(page_ids))],
        extra_context={"history_len": len(shopper.history), "query": query, "filters": key, "page": page, "total": len(order)},
        experiment=enrolment.tag if enrolment else None,
    )  # fmt: skip
    return page_ids, {"request_id": slate.request_id, "policy": policy_ref(slate)}
