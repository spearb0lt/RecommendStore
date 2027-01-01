"""The recommender engine: one request in, one sampled slate with propensities and a trace out.

    seed items  ->  retrievers  ->  merge (weighted RRF)  ->  re-rank  ->  explore (sample)  ->  slate

Runs in the API process. Imports NumPy, SciPy and ONNX Runtime only; never PyTorch.
"""

from __future__ import annotations

import hashlib
import threading
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from reco import config
from reco.experiments.position_bias import SwapConfig, draw_swap, swap_sampled
from reco.explore.sampler import ExploreConfig, sample_slate
from reco.models import load_model
from reco.models.base import HistoryBatch, Recommender
from reco.rank.candidates import clean as _clean
from reco.rank.candidates import rrf_merge as _rrf_merge
from reco.rank.candidates import top_n as _top_n
from reco.rerank.diversity import USES_VECTORS
from reco.rerank.rules import NOTES as RERANK_NOTES
from reco.rerank.rules import PRESETS, RERANKERS
from reco.serving.catalog import Catalog
from reco.serving.policy import SURFACES, PolicyBook, PolicySpec, SurfaceSpec
from reco.serving.tracing import annotate, span

MAX_SEED = 50
RECENT_ANCHORS = 3  # the home bundle block is anchored on this many of the shopper's latest items
POPULAR_ANCHORS = 6  # ... or, for a shopper with no history, on this many of the most popular items
FREE_SHIPPING_CENTS = 3500
CHEAP_ADDON_MAX = 15.0
CHEAPER_MAX_RATIO = 0.9  # a "cheaper alternative" costs at most this share of the saved item's price

# Why a slate has no items. A rail that does not apply to this request (nothing to seed it with, free
# shipping already reached) is hidden by design; the other two are failures and are what the
# empty-slate alert counts.
EMPTY_NOT_APPLICABLE = "not_applicable"
EMPTY_NO_CANDIDATES = "no_candidates"
EMPTY_NO_POLICY = "no_policy"
EMPTY_REASONS = (EMPTY_NOT_APPLICABLE, EMPTY_NO_CANDIDATES, EMPTY_NO_POLICY)


@dataclass
class RecContext:
    """Everything the engine needs to know about the shopper for one request."""

    surface: str
    history: list[int] = field(default_factory=list)  # recent interactions, oldest first
    viewed: list[int] = field(default_factory=list)  # recently viewed items, oldest first
    cart: list[int] = field(default_factory=list)
    wishlist: list[int] = field(default_factory=list)
    purchased: list[int] = field(default_factory=list)
    anchor_item: int | None = None
    candidates: np.ndarray | None = None  # item ids this request may choose from (listings, search)
    candidate_prior: np.ndarray | None = None  # text relevance aligned with `candidates` (search)
    exclude: set[int] = field(default_factory=set)
    k: int | None = None
    policy_id: str | None = None  # Lab override; None means the surface default
    reward_preset: str | None = None
    shipping_gap: float | None = None  # dollars still needed for free shipping
    seed: int | None = None  # fixed for reproducible or page-stable sampling; None draws a fresh one
    trace: bool = False
    now_ms: int | None = None
    position_swap: SwapConfig | None = None  # position-bias intervention for this request; None is off


@dataclass
class Slate:
    request_id: str
    surface: str
    title: str
    subtitle: str | None
    policy: PolicySpec
    requested_policy: str
    items: list[int]
    propensities: list[float]
    scores: list[float]
    greedy_ranks: list[int]
    pool_ids: list[int]
    pool_scores: list[float]
    seed_items: list[int]
    rng_seed: int
    explore: ExploreConfig
    reward_preset: str | None
    fallback_used: bool  # the policy's own candidates were fewer than the slate; the fallback filled in
    latency_ms: float
    traces: list[dict[str, Any]] | None = None
    notes: list[str] = field(default_factory=list)
    swap: dict[str, Any] | None = None  # the logged swap decision, when the intervention was on
    interleave: dict[str, Any] | None = None  # team attribution, when two policies were interleaved
    empty_reason: str | None = None  # why there are no items, when there are none (EMPTY_*)

    @property
    def simulated_training_data(self) -> bool:
        return self.policy.trained_on == "simulated"


class ModelStore:
    """Loads saved models on first use and keeps them. A missing artifact marks the model unavailable;
    the check is repeated after a short while, so an artifact published later is picked up without a
    restart."""

    RECHECK_SECONDS = 30.0

    def __init__(self, root: Path | None = None, only: frozenset[str] | set[str] | None = None) -> None:
        """`only` names the models this deployment publishes: anything else is treated as absent
        even when its artifact is on the disk. None means every saved model may load."""
        self.root = Path(root or config.ARTIFACTS / "models")
        self.only = None if only is None else frozenset(only)
        self._models: dict[str, Recommender] = {}
        self._missing: dict[str, float] = {}
        self._guard = threading.Lock()  # protects the creation of per-model locks
        self._loading: dict[str, threading.Lock] = {}

    def put(self, name: str, model: Recommender) -> None:
        self._models[name] = model
        self._missing.pop(name, None)

    def has(self, name: str) -> bool:
        if name in self._models:
            return True
        if self.only is not None and name not in self.only:
            return False
        checked = self._missing.get(name)
        if checked is not None and time.monotonic() - checked < self.RECHECK_SECONDS:
            return False
        if (self.root / name / "model.json").is_file():
            self._missing.pop(name, None)
            return True
        self._missing[name] = time.monotonic()
        return False

    def get(self, name: str) -> Recommender | None:
        if name in self._models:
            return self._models[name]
        if not self.has(name):
            return None
        # One load per model, however many requests ask for it at once. Without the lock every
        # request thread that arrives before the first load has finished reads the same archive
        # again: the same work several times over, and several copies in memory at the worst moment.
        with self._guard:
            lock = self._loading.setdefault(name, threading.Lock())
        with lock:
            model = self._models.get(name)
            if model is None:
                model = load_model(self.root / name)
                self._models[name] = model
        return model

    def preload(self, names: Iterable[str]) -> list[str]:
        """Load these models now, one after another, and return the ones that are present. A host
        calls it at start, so the process has its full size before the first request and no request
        pays for a load."""
        return [name for name in names if self.get(name) is not None]

    def loaded(self) -> dict[str, Recommender]:
        return dict(self._models)


class Engine:
    def __init__(self, catalog: Catalog, book: PolicyBook, models: ModelStore | None = None) -> None:
        self.catalog = catalog
        self.book = book
        self.models = models or ModelStore()
        for name, model in self.models.loaded().items():
            self._check(name, model)

    # ------------------------------------------------------------------ registry

    def _check(self, name: str, model: Recommender) -> None:
        if model.n_items != self.catalog.n_items:
            raise ValueError(
                f"model {name} was fitted on {model.n_items} items but the catalog has {self.catalog.n_items}; "
                "artifacts and catalog are from different dataset versions"
            )

    def model(self, name: str) -> Recommender | None:
        model = self.models.get(name)
        if model is not None:
            self._check(name, model)
        return model

    def _item_vectors(self) -> np.ndarray | None:
        """Unit item vectors for the similarity-based re-rankers: the text embeddings when loaded."""
        model = self.models.get("text_emb")
        return getattr(model, "item_emb", None) if model is not None else None

    def available(self, policy_id: str) -> bool:
        """A policy can serve when at least one of its retrievers is loaded. A pipeline that is missing
        some of its models degrades (and says so in its notes) instead of disappearing."""
        spec = self.book.get(policy_id)
        return spec is not None and any(self.models.has(r.model) for r in spec.retrievers)

    def missing_models(self, policy_id: str) -> list[str]:
        spec = self.book.get(policy_id)
        return [] if spec is None else [m for m in spec.models if not self.models.has(m)]

    def resolve(self, surface: str, requested: str | None) -> tuple[PolicySpec | None, str]:
        """The policy that will actually serve: the requested one, else the surface default, walking
        fallbacks until one has its artifacts loaded."""
        want = requested if requested and self.book.get(requested) else self.book.default_for(surface)
        seen: set[str] = set()
        cur: str | None = want
        while cur and cur not in seen:
            seen.add(cur)
            if self.available(cur):
                return self.book.get(cur), want
            spec = self.book.get(cur)
            cur = spec.fallback if spec else None
        for last in ("trending", "popular", "random"):
            if last not in seen and self.available(last):
                return self.book.get(last), want
        return None, want

    # ------------------------------------------------------------------ request pieces

    def _seed(self, spec: SurfaceSpec, ctx: RecContext) -> list[int]:
        if spec.seed == "history":
            seed = ctx.history
        elif spec.seed == "last_viewed":
            seed = ctx.viewed[-1:] or ctx.history[-1:]
        elif spec.seed == "recent":
            # the latest distinct items; a first-time visitor gets the most popular items as anchors
            latest = list(dict.fromkeys(reversed(ctx.viewed or ctx.history)))[:RECENT_ANCHORS][::-1]
            seed = latest or self._popular_anchors()
        elif spec.seed == "anchor":
            seed = [ctx.anchor_item] if ctx.anchor_item is not None else []
        elif spec.seed == "cart":
            seed = ctx.cart
        elif spec.seed == "wishlist":
            seed = ctx.wishlist
        elif spec.seed == "purchased":
            seed = ctx.purchased
        else:
            seed = []
        return [int(i) for i in seed if self.catalog.valid(i)][-MAX_SEED:]

    def _popular_anchors(self) -> list[int]:
        pop = self.catalog.popularity
        top = np.lexsort((np.arange(len(pop)), -pop))[:POPULAR_ANCHORS]  # ties broken by item index
        return [int(i) for i in top]

    def _eligible(self, spec: SurfaceSpec, ctx: RecContext, seed: list[int]) -> np.ndarray:
        cat = self.catalog
        if ctx.candidates is not None:
            m = np.zeros(cat.n_items, dtype=bool)
            m[np.asarray(ctx.candidates, dtype=np.int64)] = True
        else:
            m = np.ones(cat.n_items, dtype=bool)
        wide = m  # before the category restriction; the substitute scope may have to come back to it
        if spec.scope in ("same_l1", "substitute") and seed:
            m = m & np.isin(cat.cat_l1, cat.cat_l1[seed])
        elif spec.scope == "complement" and seed:
            # a complement is not another one of the same thing: leave out the seeds' own leaf categories
            m &= ~np.isin(cat.cat, cat.cat[seed])
        elif spec.scope == "new":
            m &= cat.is_new
        elif spec.scope == "shipping_gap":
            gap = max(float(ctx.shipping_gap or 0.0), 0.0)
            m &= (cat.price >= gap) & (cat.price <= max(gap * 1.6, gap + 8.0))
        elif spec.scope == "cheap":
            m &= cat.price <= CHEAP_ADDON_MAX
        elif spec.scope == "cheaper":
            # the same product type as one of the seeds, and clearly below that seed's own price
            alt = np.zeros(cat.n_items, dtype=bool)
            for s in seed:
                if cat.price[s] > 0:
                    alt |= (
                        (cat.cat == cat.cat[s])
                        & (cat.price > 0)
                        & (cat.price <= cat.price[s] * CHEAPER_MAX_RATIO)
                    )
            m &= alt
        drop = set(ctx.exclude) | set(ctx.cart) | set(ctx.purchased)
        if ctx.anchor_item is not None:
            drop.add(int(ctx.anchor_item))
        if spec.scope != "given":
            drop |= (
                set(seed) if spec.seed in ("anchor", "last_viewed", "recent", "wishlist", "cart") else set()
            )
            if spec.exclude_history:
                drop |= set(ctx.history) | set(ctx.wishlist)
        else:
            drop = set(ctx.exclude)  # a listing shows everything that matches, including owned items
        idx = [i for i in drop if cat.valid(i)]
        if idx:
            m[np.asarray(idx, dtype=np.int64)] = False
            wide[np.asarray(idx, dtype=np.int64)] = False
        if spec.scope == "substitute" and seed:
            # a substitute is the same product type. A type with too few items to fill the rail keeps
            # its parent category as the pool, and a parent category that is too small as well (the
            # source has promotional nodes holding a handful of products, or one) keeps the
            # department. `_same_type_first` then puts the closer items first.
            k = int(ctx.k or spec.k)
            own = m & np.isin(cat.cat, cat.cat[seed])
            if int(own.sum()) >= k:
                m = own
            elif int(m.sum()) < k:
                m = wide & np.isin(cat.dept_idx, cat.dept_idx[seed])
        return m

    def _same_type_first(
        self, ids: np.ndarray, scores: np.ndarray, seed: list[int], eligible: np.ndarray, want: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Order a substitute pool so that the seed's own product type leads.

        Items of that type which no retriever returned are added (most popular first): for a small
        type, such as the eleven consoles among several hundred accessories, the neighbours of an
        item are mostly things bought with it, not things bought instead of it. A pool of the size
        the request wants (`want`) keeps that size, so the added items displace the weakest items of
        the wider category; a smaller pool grows up to it, which is how products of the type that
        nobody has interacted with reach a rail whose policy knows interactions only.

        Where the pool had to be widened to the department (`_eligible`), the seed's parent category
        comes before the rest of the department in the same way, and its product type before that.
        """
        cat = self.catalog
        parent = np.isin(cat.cat_l1, cat.cat_l1[seed])
        if bool((eligible & ~parent).any()):
            ids, scores = self._lead_with(ids, scores, parent, eligible, want)
        return self._lead_with(ids, scores, np.isin(cat.cat, cat.cat[seed]), eligible, want)

    def _lead_with(
        self, ids: np.ndarray, scores: np.ndarray, group: np.ndarray, eligible: np.ndarray, want: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Move the pool's items of `group` (a mask over the catalog) to the front, keeping their
        order, and add the group's eligible items that are not in the pool, most popular first. The
        result has `want` items at most, or as many as the pool had if that was more."""
        cat = self.catalog
        own = group[ids]
        missing = np.flatnonzero(group & eligible)
        missing = missing[~np.isin(missing, ids)]
        if own.all() and len(missing) == 0:
            return ids, scores
        missing = missing[np.lexsort((missing, -cat.popularity[missing]))]
        size = max(len(ids), int(want))
        out = np.concatenate([ids[own], missing, ids[~own]])[:size].astype(ids.dtype)
        return out, np.linspace(1.0, 0.0, num=len(out)) if len(out) > 1 else np.ones(len(out))

    def _score_policy(
        self, policy: PolicySpec, seed: list[int], eligible: np.ndarray, ctx: RecContext, want: int
    ) -> tuple[np.ndarray, np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]:
        """Candidates of one policy: ids best first, merged scores, and each retriever's ranked list
        (ids best first with their scores). The cutting and merging rules are in reco.rank.candidates,
        shared with the offline path of the ranker.

        A retriever normally gives as many items as the pool needs. Under a learned ranker it gives
        exactly its configured n, because the ranker's features (rank and rescaled score inside a
        list) were learned on lists of that length."""
        exact = self._ranker(policy) is not None
        batch = HistoryBatch(items=[np.asarray(seed, dtype=np.int32)], now_ms=ctx.now_ms)
        lists: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        weights: dict[str, float] = {}
        for r in policy.retrievers:
            model = self.model(r.model)
            if model is None or (model.uses_history and not seed):
                continue
            s = _clean(model.score(batch)[0], model.family)
            s[~eligible] = -np.inf
            top = _top_n(s, r.n if exact else max(r.n, want))
            if len(top) == 0:
                continue
            lists[r.model] = (top, s[top])
            weights[r.model] = r.weight
        if not lists:
            return np.empty(0, dtype=np.int64), np.empty(0), lists
        if len(lists) == 1:
            ids, sc = next(iter(lists.values()))
            return ids, sc, lists
        ids, sc = _rrf_merge([(weights[name], top) for name, (top, _) in lists.items()])
        return ids, sc, lists

    def _ranker(self, policy: PolicySpec) -> Recommender | None:
        """The policy's learned ranker, bound to this engine's models, when its artifact is loaded
        and every retriever it was trained on is loaded too. A ranker's features describe where an
        item stands in each of those lists; with a list missing it would score inputs it never saw
        in training, so the policy serves its merged order instead and says so."""
        if not policy.ranker or not self.models.has(policy.ranker):
            return None
        ranker = self.model(policy.ranker)
        if ranker is None or not hasattr(ranker, "rank"):
            return None
        if self._ranker_gaps(ranker):
            return None
        if getattr(ranker, "_lookup", None) is None:
            ranker.bind(self.models.get)  # type: ignore[attr-defined]
        return ranker

    def _ranker_gaps(self, ranker: Recommender) -> list[str]:
        """Retrievers (and the text vectors) a learned ranker was trained on that are not loaded."""
        needed = list(getattr(ranker, "source_names", ()))
        text = getattr(ranker, "params", {}).get("text_model")
        if text and text not in needed:
            needed.append(text)
        return [name for name in needed if not self.models.has(name)]

    # ------------------------------------------------------------------ the request

    def recommend(self, ctx: RecContext) -> Slate:
        """One slate. With tracing configured (reco/serving/tracing.py) the request is one span with
        a child per stage; without it the wrappers do nothing."""
        with span(
            "reco.recommend", **{"reco.surface": ctx.surface, "reco.requested_policy": ctx.policy_id}
        ) as sp:
            slate = self._recommend(ctx)
            annotate(
                sp,
                **{
                    "reco.policy": slate.policy.id,
                    "reco.items": len(slate.items),
                    "reco.fallback_used": slate.fallback_used,
                    "reco.request_id": slate.request_id,
                    # the engine's own high-resolution timing: span clocks are coarse on Windows
                    "reco.latency_ms": round(slate.latency_ms, 3),
                },
            )
            return slate

    def _recommend(self, ctx: RecContext) -> Slate:
        t0 = time.perf_counter()
        spec = SURFACES[ctx.surface]
        k = int(ctx.k or spec.k)
        request_id = uuid.uuid4().hex
        rng_seed = int(ctx.seed) if ctx.seed is not None else int.from_bytes(uuid.uuid4().bytes[:6], "big")
        policy, requested = self.resolve(ctx.surface, ctx.policy_id)
        seed = self._seed(spec, ctx)
        notes: list[str] = []

        def empty(reason: str, code: str) -> Slate:
            return Slate(
                request_id=request_id, surface=ctx.surface, title=self._title(spec, seed), subtitle=spec.subtitle,
                policy=policy or _NO_POLICY, requested_policy=requested, items=[], propensities=[], scores=[],
                greedy_ranks=[], pool_ids=[], pool_scores=[], seed_items=seed, rng_seed=rng_seed,
                explore=SURFACES[ctx.surface].explore or (policy.explore if policy else ExploreConfig()),
                reward_preset=ctx.reward_preset, fallback_used=False,
                latency_ms=(time.perf_counter() - t0) * 1000, traces=[] if ctx.trace else None, notes=[reason],
                empty_reason=code,
            )  # fmt: skip

        if policy is None:
            return empty("no policy has its artifacts loaded", EMPTY_NO_POLICY)
        if spec.needs_seed and not seed:
            return empty("nothing to seed this rail with", EMPTY_NOT_APPLICABLE)
        if spec.scope == "shipping_gap" and not (ctx.shipping_gap and ctx.shipping_gap > 0):
            return empty("free shipping already reached", EMPTY_NOT_APPLICABLE)
        if policy.id != requested:
            notes.append(f"{requested} is not available here; served by {policy.id}")
        missing = self.missing_models(policy.id)
        if missing:
            notes.append(f"running without {', '.join(missing)} (not loaded on this deployment)")
        if policy.ranker and policy.ranker not in missing and self._ranker(policy) is None:
            notes.append(
                f"{policy.ranker} is loaded but not used: it needs every retriever it was trained on; "
                "the merged order is served"
            )

        explore = spec.explore or policy.explore
        eligible = self._eligible(spec, ctx, seed)
        pool_target = explore.pool_size(k, int(eligible.sum()))
        with span("reco.retrieve", **{"reco.retrievers": len(policy.retrievers)}) as sp:
            ids, scores, lists = self._score_policy(policy, seed, eligible, ctx, pool_target)
            annotate(sp, **{"reco.candidates": len(ids), "reco.lists": len(lists)})
        per_model = {
            name: {int(i): (float(sc), rank) for rank, (i, sc) in enumerate(zip(top, vals, strict=True))}
            for name, (top, vals) in lists.items()
        }
        # the learned ranker re-scores every merged candidate; only then is the pool cut to size
        retrieval_rank = {int(i): r for r, i in enumerate(ids)}
        retrieval_score = {int(i): float(v) for i, v in zip(ids, scores, strict=True)}
        ranker = self._ranker(policy) if len(ids) else None
        if ranker is not None:
            with span("reco.rank", **{"reco.ranker": policy.ranker, "reco.candidates": len(ids)}):
                ranked = ranker.rank(np.asarray(seed, dtype=np.int64), ids, lists)  # type: ignore[attr-defined]
                order = np.lexsort((ids, -ranked))
                ids, scores = ids[order], ranked[order]
        prior_note = None
        if ctx.candidate_prior is not None and ctx.candidates is not None:
            ids, scores, prior_note = self._blend_text_prior(ids, scores, ctx)

        # fallback: top up from the fallback policy when the primary cannot fill the pool. The pool is
        # larger than the slate (the exploration layer draws from it), so a top-up alone says little:
        # a same-category rail rarely has a pool's worth of neighbours and still fills its slate with
        # them. `fallback_used` therefore means the policy's own candidates did not fill the *slate*.
        own = len(ids)
        fallback_used = False
        fb_from: dict[int, str] = {}
        cur = policy
        hops = 0
        while len(ids) < pool_target and cur.fallback and hops < 3:
            fb = self.book.get(cur.fallback)
            hops += 1
            if fb is None or not self.available(fb.id) or fb.id == cur.id:
                break
            still = eligible.copy()
            still[ids] = False
            f_ids, _f_scores, _ = self._score_policy(fb, seed, still, ctx, pool_target - len(ids))
            f_ids = f_ids[: pool_target - len(ids)]
            if len(f_ids):
                floor = float(scores.min()) if len(scores) else 0.0
                spread = float(scores.max() - scores.min()) if len(scores) > 1 else 1.0
                step = max(spread, 1e-6) * 0.01
                f_scores = floor - step * (1 + np.arange(len(f_ids)))
                for i in f_ids:
                    fb_from[int(i)] = fb.id
                ids = np.concatenate([ids, f_ids])
                scores = np.concatenate([scores, f_scores])
                fallback_used = own < k
            cur = fb
        if len(ids) == 0:
            return empty("no eligible candidates", EMPTY_NO_CANDIDATES)

        ids, scores = ids[:pool_target], scores[:pool_target]
        merged_rank = {int(i): r for r, i in enumerate(ids)}
        merged_score = {int(i): float(s) for i, s in zip(ids, scores, strict=True)}

        rr_ctx = {
            **policy.params,
            "k": k,
            "reward_preset": ctx.reward_preset,
            "history": ctx.history,
            "seed_items": seed,
            "surface": ctx.surface,
            "vectors": self._item_vectors() if USES_VECTORS.intersection(policy.rerankers) else None,
        }
        applied: list[str] = []
        with span("reco.rerank") as sp:
            for name in policy.rerankers:
                if name == "preset" and not ctx.reward_preset:
                    continue
                fn = RERANKERS.get(name)
                if fn is None:
                    continue
                ids, scores = fn(ids, scores, self.catalog, rr_ctx)
                applied.append(name)
            if ctx.reward_preset and "preset" not in policy.rerankers and ctx.reward_preset in PRESETS:
                ids, scores = RERANKERS["preset"](ids, scores, self.catalog, rr_ctx)
                applied.append("preset")
            if spec.scope == "substitute" and seed:
                before = ids
                ids, scores = self._same_type_first(ids, scores, seed, eligible, pool_target)
                if ids is not before:
                    applied.append("same_type_first")
            annotate(sp, **{"reco.rerankers": ",".join(applied), "reco.pool": len(ids)})
        rerank_rank = {int(i): r for r, i in enumerate(ids)}

        with span("reco.explore", **{"reco.k": k}):
            rng = np.random.default_rng(rng_seed)
            sampled = sample_slate(scores, k, explore, rng)
            # position-bias intervention: a randomised adjacent swap after the draw, from its own random
            # stream. Each item keeps the propensity it was drawn with; the decision is logged in `swap`.
            swap = draw_swap(ctx.position_swap, len(sampled.order), rng_seed)
            sampled = swap_sampled(sampled, swap)
            chosen = ids[sampled.order]

        traces = None
        if ctx.trace:
            traces = []
            contributions = (
                ranker.explain(np.asarray(seed, dtype=np.int64), chosen, lists)  # type: ignore[attr-defined]
                if ranker is not None
                else None
            )
            for pos, item in enumerate(chosen):
                item = int(item)
                stages: list[dict[str, Any]] = []
                for model_name, table in per_model.items():
                    if item in table:
                        sc, rank = table[item]
                        stages.append(
                            {
                                "stage": "retrieval",
                                "name": model_name,
                                "score": sc,
                                "rank": rank + 1,
                                "note": None,
                            }
                        )
                if item in fb_from:
                    stages.append(
                        {
                            "stage": "retrieval",
                            "name": fb_from[item],
                            "score": None,
                            "rank": None,
                            "note": "fallback: the main policy ran out of candidates",
                        }
                    )
                merge_name = "weighted RRF" if len(policy.retrievers) > 1 else policy.retrievers[0].model
                if ranker is not None:
                    if item in retrieval_rank:
                        stages.append({
                            "stage": "ranking", "name": merge_name, "score": retrieval_score[item],
                            "rank": retrieval_rank[item] + 1, "note": "candidate order before the ranker",
                        })  # fmt: skip
                    merge_name = f"{policy.ranker} (learned ranker)"
                if item in merged_rank:
                    stages.append({
                        "stage": "ranking",
                        "name": merge_name,
                        "score": merged_score.get(item), "rank": merged_rank[item] + 1,
                        "note": prior_note,
                    })  # fmt: skip
                else:  # only `_same_type_first` adds items after the merge
                    stages.append({
                        "stage": "retrieval", "name": "same product type", "score": None, "rank": None,
                        "note": "not among the neighbours; added because it is the same product type, or the "
                        "same category where the type has too few products",
                    })  # fmt: skip
                for name in applied:
                    note = (
                        f"reward preset: {ctx.reward_preset}"
                        if name == "preset"
                        else RERANK_NOTES.get(name, "re-ranked")
                    )
                    stages.append(
                        {
                            "stage": "rerank",
                            "name": name,
                            "score": None,
                            "rank": rerank_rank.get(item, 0) + 1,
                            "note": note,
                        }
                    )
                stages.append({
                    "stage": "explore", "name": "plackett-luce + uniform floor",
                    "score": float(sampled.propensity[pos]), "rank": pos + 1,
                    "note": f"would be #{int(sampled.greedy_rank[pos]) + 1} without exploration; pool of {sampled.pool_size}",
                })  # fmt: skip
                traces.append({
                    "stages": stages, "contributions": contributions[pos] if contributions and item not in fb_from else [],
                    "propensity": float(sampled.propensity[pos]),
                    "final_score": float(scores[sampled.order[pos]]), "explanation": None,
                })  # fmt: skip

        return Slate(
            request_id=request_id,
            surface=ctx.surface,
            title=self._title(spec, seed),
            subtitle=spec.subtitle,
            policy=policy,
            requested_policy=requested,
            items=[int(i) for i in chosen],
            propensities=[float(p) for p in sampled.propensity],
            scores=[float(scores[j]) for j in sampled.order],
            greedy_ranks=[int(r) for r in sampled.greedy_rank],
            pool_ids=[int(i) for i in ids],
            pool_scores=[float(s) for s in scores],
            seed_items=seed,
            rng_seed=rng_seed,
            explore=explore,
            reward_preset=ctx.reward_preset,
            fallback_used=fallback_used,
            latency_ms=(time.perf_counter() - t0) * 1000,
            traces=traces,
            notes=notes,
            swap=swap.to_json() if swap is not None else None,
        )

    def order_listing(self, ctx: RecContext, head: int = 48) -> tuple[Slate, np.ndarray, int]:
        """Order a whole listing or search result.

        The first `head` positions are sampled by the exploration layer and carry propensities. The rest
        follow deterministically: remaining scored candidates by score, then everything else in the
        order it was given (text relevance for search, popularity for a listing). Returns the slate for
        the head, the full ordering, and the head length.
        """
        assert ctx.candidates is not None, "order_listing needs the candidate set"
        cand = np.asarray(ctx.candidates, dtype=np.int64)
        # a listing must look ordered and stay stable across pages: no position swap here
        slate = self.recommend(
            RecContext(**{**ctx.__dict__, "k": min(head, len(cand)), "position_swap": None})
        )
        chosen = np.asarray(slate.items, dtype=np.int64)
        used = set(slate.items)
        rest_scored = [i for i in slate.pool_ids if i not in used]
        used.update(rest_scored)
        rest = [int(i) for i in cand if int(i) not in used]
        order = np.concatenate(
            [chosen, np.asarray(rest_scored, dtype=np.int64), np.asarray(rest, dtype=np.int64)]
        )
        return slate, order, len(chosen)

    def _blend_text_prior(self, ids: np.ndarray, scores: np.ndarray, ctx: RecContext):
        """Search re-ranking: text relevance decides, personal score nudges. Every search hit stays in."""
        cand = np.asarray(ctx.candidates, dtype=np.int64)
        prior = np.asarray(ctx.candidate_prior, dtype=np.float64)
        text = prior / max(float(prior.max()), 1e-9)
        personal = np.zeros(len(cand))
        if len(ids):
            lo, hi = float(scores.min()), float(scores.max())
            norm = (scores - lo) / (hi - lo) if hi - lo > 1e-12 else np.ones(len(scores))
            pos = {int(i): j for j, i in enumerate(cand)}
            for i, s in zip(ids, norm, strict=True):
                j = pos.get(int(i))
                if j is not None:
                    personal[j] = 0.25 + 0.75 * s
        blended = text * (1.0 + 0.35 * personal)
        order = np.lexsort((cand, -blended))
        return cand[order], blended[order], "text relevance x (1 + 0.35 x personal score)"

    def _title(self, spec: SurfaceSpec, seed: list[int]) -> str:
        if spec.id == "home_because_viewed" and seed:
            title = self.catalog.title[seed[-1]]
            short = title if len(title) <= 48 else title[:47].rsplit(" ", 1)[0] + "…"
            return f"Because you viewed {short}"
        return spec.title

    # ------------------------------------------------------------------ helpers for the Lab

    def slate_metrics(self, items: list[int]) -> dict[str, float]:
        if not items:
            return {}
        cat = self.catalog
        ids = np.asarray(items, dtype=np.int64)
        median_pop = float(np.median(cat.popularity))
        return {
            "avg_price": round(float(cat.price[ids].mean()), 2),
            "categories": float(len(set(cat.cat[ids].tolist()))),
            "departments": float(len(set(cat.dept_idx[ids].tolist()))),
            "brands": float(len({cat.brand[int(i)] for i in ids})),
            "long_tail_share": round(float((cat.popularity[ids] <= median_pop).mean()), 3),
            "new_item_share": round(float(cat.is_new[ids].mean()), 3),
            "avg_rating": round(
                float(np.nanmean(np.where(np.isnan(cat.rating[ids]), np.nan, cat.rating[ids]))), 2
            )
            if not np.all(np.isnan(cat.rating[ids]))
            else 0.0,
        }


_NO_POLICY = PolicySpec(
    id="none", name="No policy available", family="baseline", description="", retrievers=()
)


def stable_seed(*parts: Any) -> int:
    """A seed that is the same for the same inputs: used so a paged listing keeps one order across pages."""
    digest = hashlib.blake2b("|".join(str(p) for p in parts).encode(), digest_size=6).digest()
    return int.from_bytes(digest, "big")
