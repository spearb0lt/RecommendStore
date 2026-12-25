"""Re-rankers that need only catalog attributes: diversity by category and brand, and reward presets.

A re-ranker takes the candidate pool (ids and scores, best first) and returns it reordered with
adjusted scores. Scores coming out are non-increasing, so the exploration layer can treat them like
any other scores. Embedding-based MMR, DPP and calibration live in `reco.rerank.diversity`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from reco.explore.sampler import scale_scores
from reco.serving.catalog import Catalog

RerankFn = Callable[[np.ndarray, np.ndarray, Catalog, dict], tuple[np.ndarray, np.ndarray]]


def _monotone(values: np.ndarray) -> np.ndarray:
    return np.minimum.accumulate(values)


def diversify(
    ids: np.ndarray, scores: np.ndarray, catalog: Catalog, ctx: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy re-ranking that discounts an item for each already-placed item sharing its leaf category
    or brand. The classic MMR shape, with "similarity" read off the catalog instead of an embedding."""
    lam_cat = float(ctx.get("lam_category", 0.12))
    lam_brand = float(ctx.get("lam_brand", 0.10))
    n = len(ids)
    if n <= 2:
        return ids, scores
    base = scale_scores(scores)
    cats = catalog.cat[ids]
    brands = [catalog.brand[int(i)].lower() for i in ids]
    cat_seen: dict[int, int] = {}
    brand_seen: dict[str, int] = {}
    alive = np.ones(n, dtype=bool)
    order = np.empty(n, dtype=np.int64)
    value = np.empty(n, dtype=np.float64)
    penalty = np.zeros(n, dtype=np.float64)
    for j in range(n):
        cand = np.where(alive, base - penalty, -np.inf)
        pick = int(np.argmax(cand))
        order[j], value[j] = pick, cand[pick]
        alive[pick] = False
        c, b = int(cats[pick]), brands[pick]
        cat_seen[c] = cat_seen.get(c, 0) + 1
        penalty[cats == c] += lam_cat
        if b:
            brand_seen[b] = brand_seen.get(b, 0) + 1
            penalty[np.fromiter((x == b for x in brands), dtype=bool, count=n)] += lam_brand
    return ids[order], _monotone(value)


@dataclass(frozen=True)
class Preset:
    """A reward preset as a scalarisation of per-item objectives. Weights multiply z-scored objectives
    that are added to the scaled relevance score; `tail_floor` is a hard exposure constraint."""

    name: str
    description: str
    w_price: float = 0.0
    w_rating: float = 0.0
    w_novelty: float = 0.0
    tail_floor: float = 0.0  # minimum share of the slate from below-median-popularity items


PRESETS: dict[str, Preset] = {
    p.name: p
    for p in (
        Preset("engagement", "Relevance only: what the shopper is most likely to click."),
        Preset(
            "conversion", "Relevance, nudged toward well-rated items shoppers finish buying.", w_rating=0.20
        ),
        Preset("revenue", "Relevance times expected basket value: favours higher prices.", w_price=0.25),
        Preset("discovery", "Relevance plus novelty: favours long-tail and new items.", w_novelty=0.30),
        Preset(
            "balanced", "A mix of value, quality and novelty.", w_price=0.10, w_rating=0.10, w_novelty=0.12
        ),
        Preset(
            "constrained",
            "Revenue objective under an exposure constraint: at least 30% of the slate from the long tail.",
            w_price=0.25,
            tail_floor=0.30,
        ),
    )
}


def _z(x: np.ndarray) -> np.ndarray:
    sd = float(x.std())
    return np.zeros_like(x, dtype=np.float64) if sd < 1e-9 else (x - x.mean()) / sd


def apply_preset(
    ids: np.ndarray, scores: np.ndarray, catalog: Catalog, ctx: dict
) -> tuple[np.ndarray, np.ndarray]:
    preset = PRESETS.get(str(ctx.get("reward_preset") or "engagement"))
    if preset is None or len(ids) <= 1:
        return ids, scores
    base = scale_scores(scores)
    adj = base.copy()
    if preset.w_price:
        adj += preset.w_price * 0.25 * np.clip(_z(np.log(catalog.price[ids].astype(np.float64))), -2, 2)
    if preset.w_rating:
        adj += preset.w_rating * 0.25 * np.clip(_z(catalog.bayes_rating()[ids].astype(np.float64)), -2, 2)
    if preset.w_novelty:
        adj += preset.w_novelty * 0.25 * np.clip(-_z(catalog.popularity[ids].astype(np.float64)), -2, 2)
    order = np.argsort(-adj, kind="stable")
    ids, adj = ids[order], adj[order]
    if preset.tail_floor > 0:
        k = int(ctx.get("k", 12))
        ids, adj = _enforce_tail_floor(ids, adj, catalog, k, preset.tail_floor)
    return ids, _monotone(adj)


def _enforce_tail_floor(ids: np.ndarray, scores: np.ndarray, catalog: Catalog, k: int, share: float):
    """Promote the best long-tail candidates into the top k until they make up `share` of it."""
    median = float(np.median(catalog.popularity))
    is_tail = catalog.popularity[ids] <= median
    k = min(k, len(ids))
    need = int(np.ceil(share * k)) - int(is_tail[:k].sum())
    if need <= 0:
        return ids, scores
    promote = [i for i in range(k, len(ids)) if is_tail[i]][:need]
    if not promote:
        return ids, scores
    demote = [i for i in range(k - 1, -1, -1) if not is_tail[i]][: len(promote)]
    order = list(range(len(ids)))
    for p, d in zip(promote, demote, strict=False):
        order[p], order[d] = order[d], order[p]
    order_arr = np.asarray(order)
    # keep the score vector sorted: positions keep their scores, items move
    return ids[order_arr], scores


RERANKERS: dict[str, RerankFn] = {"diversify": diversify, "preset": apply_preset}


def _register_diversity() -> None:
    from reco.rerank import diversity

    RERANKERS.update(
        mmr=diversity.mmr,
        dpp=diversity.dpp,
        calibrate=diversity.calibrate,
        exposure_cap=diversity.exposure_cap,
        business_rules=diversity.business_rules,
    )


_register_diversity()

# What each re-ranker did, in the words the Lab inspector shows next to an item.
NOTES: dict[str, str] = {
    "diversify": "category and brand diversity",
    "mmr": "maximal marginal relevance: relevance against similarity to what is already placed",
    "dpp": "determinantal point process: a set that is relevant and spread out",
    "calibrate": "category mix calibrated to the history",
    "exposure_cap": "cap on the share of exposure given to the most popular items",
    "business_rules": "merchandising rules: brand limit and price ceiling",
    "same_type_first": "substitutes lead: the same product type before the rest of its category",
    "llm": "language-model re-rank of the top candidates (only in full LLM mode)",
}
