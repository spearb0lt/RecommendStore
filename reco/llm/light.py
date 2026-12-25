"""Light mode: one-sentence "why this" explanations and bundle names.

Neither adds latency to a recommendation request. The request path only builds a template sentence
and reads the cache. On a cache miss the template is served and a background worker asks the model,
batching a whole slate into one call; the next request for the same pair gets the cached sentence.
A provider failure, an exhausted budget or an answer that fails validation leaves the template in
place, silently.

Explanations are grounded: the model sees only the facts the engine supplies (the anchor item, shared
category or brand, co-purchase evidence, the retrievers that found the item, the policy name).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from reco.llm import safety
from reco.llm.cache import ResponseCache, cache_key, prompt_hash
from reco.llm.router import LlmRouter
from reco.llm.types import ChatRequest, LlmError, Message
from reco.serving.catalog import Catalog

log = logging.getLogger("reco.llm")

PROMPT_VERSION = "explain-v1"
BUNDLE_PROMPT_VERSION = "bundle-v1"
NEGATIVE = ""  # cached when the model's answer was unusable, so the same miss is not retried all day

EXPLAIN_SYSTEM = (
    "You write short explanations of why an online store recommended a product. "
    "For each numbered entry, write one sentence of at most 22 words, addressed to the shopper, that says "
    "why the product was recommended. Use only the facts in that entry: the reason, the anchor product "
    "(the one the shopper looked at or bought), and a shared category or brand. You may shorten product "
    "names. Do not invent features, prices, discounts, ratings or claims that are not in the entry. Do not "
    "mention entry numbers or the word 'recommender'. Plain text, no links.\n"
    + safety.DATA_RULE
    + '\nAnswer with one JSON object and nothing else: {"explanations": [{"n": 1, "text": "..."}]}'
)

BUNDLE_SYSTEM = (
    "You name product bundles for an online store. For each numbered bundle, write a short, plain name of "
    "two to five words that describes what the products are for together. Use only the product types "
    "and categories given. No brand names, no prices, no numbers, no claims, no emoji, no links.\n"
    + safety.DATA_RULE
    + '\nAnswer with one JSON object and nothing else: {"names": [{"n": 1, "text": "..."}]}'
)

COPURCHASE_MODELS = {"copurchase"}
SIMILAR_MODELS = {"itemknn", "rp3beta", "ease", "als"}
POPULAR_MODELS = {"popular", "trending", "category_popular"}


@dataclass(frozen=True)
class ExplainFacts:
    """Everything the model is allowed to know about one recommended item. All of it comes from the
    engine's trace and the catalog; none of it is the model's to invent."""

    item_id: int
    item_title: str
    item_category: str
    anchor_id: int | None
    anchor_title: str | None
    shared_category: str | None
    shared_brand: str | None
    copurchase: bool
    retrievers: tuple[str, ...]
    policy_name: str
    surface_title: str

    def reason(self) -> str:
        if self.copurchase and self.anchor_title:
            return "bought_together"
        if self.anchor_title and (self.shared_category or self.shared_brand):
            return "similar"
        if self.retrievers and set(self.retrievers) <= POPULAR_MODELS:
            return "popular"
        if self.anchor_title:
            return "related"
        return "picked"

    def template(self) -> str:
        """The sentence shown until (or instead of) the model's. Deterministic and always available."""
        anchor = _short(self.anchor_title or "", 60)
        reason = self.reason()
        if reason == "bought_together":
            return f"Shoppers often buy this together with {anchor}."
        if reason == "similar":
            if self.shared_brand and self.shared_category:
                return f"Like {anchor}: also from {self.shared_brand}, in {self.shared_category}."
            if self.shared_brand:
                return f"From {self.shared_brand}, the same brand as {anchor}."
            return f"In {self.shared_category}, the same category as {anchor}."
        if reason == "popular":
            return f"Popular with shoppers right now in {self.item_category}."
        if reason == "related":
            return f"Shoppers who chose {anchor} also chose this."
        return f"Picked by the {self.policy_name} recommender from your recent activity."

    def payload(self, n: int) -> dict[str, Any]:
        """The cleaned, delimited form given to the model."""
        out: dict[str, Any] = {
            "n": n,
            "product": safety.clean_text(self.item_title),
            "category": safety.clean_text(self.item_category, safety.FIELD_CHARS),
            "reason": self.reason(),
            "recommender": safety.clean_text(self.policy_name, safety.FIELD_CHARS),
        }
        if self.anchor_title:
            out["anchor_product"] = safety.clean_text(self.anchor_title)
        if self.shared_category:
            out["shared_category"] = safety.clean_text(self.shared_category, safety.FIELD_CHARS)
        if self.shared_brand:
            out["shared_brand"] = safety.clean_text(self.shared_brand, safety.FIELD_CHARS)
        return out

    def key(self, mode: str) -> str:
        digest = prompt_hash(
            PROMPT_VERSION,
            self.reason(),
            self.item_title,
            self.anchor_title,
            self.shared_category,
            self.shared_brand,
            self.policy_name,
        )
        ids = [self.item_id] if self.anchor_id is None else [self.anchor_id, self.item_id]
        return cache_key("explain", mode, digest, ids)


def _short(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "…"


def facts_for(
    catalog: Catalog,
    item: int,
    seed_items: Sequence[int],
    anchor_item: int | None,
    retrievers: Sequence[str],
    policy_name: str,
    surface_title: str,
) -> ExplainFacts:
    """Collect the facts for one recommended item. The anchor is the product the request was about, or
    the most recent seed item that shares a category or brand with the recommendation."""
    item = int(item)
    seeds = [int(s) for s in seed_items if catalog.valid(s) and int(s) != item]
    brand = catalog.brand[item].strip()
    anchor = int(anchor_item) if anchor_item is not None and catalog.valid(anchor_item) else None
    if anchor is None:
        for s in reversed(seeds):
            if catalog.cat[s] == catalog.cat[item] or (
                brand and catalog.brand[s].strip().lower() == brand.lower()
            ):
                anchor = s
                break
        if anchor is None and seeds:
            anchor = seeds[-1]
    shared_cat = shared_brand = None
    if anchor is not None:
        if catalog.cat[anchor] == catalog.cat[item]:
            shared_cat = catalog.cat_name.get(int(catalog.cat[item]))
        elif catalog.cat_l1[anchor] == catalog.cat_l1[item]:
            shared_cat = catalog.cat_name.get(int(catalog.cat_l1[item]))
        if brand and catalog.brand[anchor].strip().lower() == brand.lower():
            shared_brand = brand
    names = tuple(dict.fromkeys(retrievers))
    return ExplainFacts(
        item_id=item,
        item_title=catalog.title[item],
        item_category=catalog.cat_name.get(int(catalog.cat[item]), "this category"),
        anchor_id=anchor,
        anchor_title=catalog.title[anchor] if anchor is not None else None,
        shared_category=shared_cat,
        shared_brand=shared_brand,
        copurchase=bool(set(names) & COPURCHASE_MODELS) and anchor is not None,
        retrievers=names,
        policy_name=policy_name,
        surface_title=surface_title,
    )


# --------------------------------------------------------------------------------------
# background work
# --------------------------------------------------------------------------------------


class BackgroundFiller:
    """Runs cache fills off the request path. The queue is bounded: when it is full, new work is
    dropped (the template stays) instead of piling up behind a slow provider."""

    def __init__(self, workers: int = 1, max_pending: int = 64) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max(workers, 1), thread_name_prefix="llm-fill")
        self._max = max_pending
        self._lock = threading.Lock()
        self._pending: dict[str, Future] = {}
        self.dropped = 0

    def submit(self, key: str, fn: Callable[[], None]) -> bool:
        with self._lock:
            if key in self._pending:
                return False
            if len(self._pending) >= self._max:
                self.dropped += 1
                return False
            future = self._pool.submit(self._run, key, fn)
            self._pending[key] = future
        return True

    def _run(self, key: str, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception as exc:  # a background fill must never take the worker down
            log.warning("llm background fill failed: %s", type(exc).__name__)
        finally:
            with self._lock:
                self._pending.pop(key, None)

    def pending(self) -> int:
        with self._lock:
            return len(self._pending)

    def drain(self, timeout: float = 30.0) -> None:
        """Wait for the work queued so far (tests and scripts)."""
        with self._lock:
            futures = list(self._pending.values())
        for f in futures:
            f.result(timeout=timeout)

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


class InlineFiller(BackgroundFiller):
    """Runs the work at once, in the caller's thread. For tests and offline scripts."""

    def __init__(self) -> None:
        self.dropped = 0

    def submit(self, key: str, fn: Callable[[], None]) -> bool:
        fn()
        return True

    def pending(self) -> int:
        return 0

    def drain(self, timeout: float = 30.0) -> None:
        pass

    def close(self) -> None:
        pass


# --------------------------------------------------------------------------------------
# the two light features
# --------------------------------------------------------------------------------------


def _numbered(reply: str, field: str) -> dict[int, Any]:
    doc = safety.parse_json_object(reply) or {}
    out: dict[int, Any] = {}
    rows = doc.get(field)
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict) and isinstance(row.get("n"), int) and not isinstance(row["n"], bool):
            out.setdefault(row["n"], row.get("text"))
    return out


class Explainer:
    def __init__(
        self,
        router: LlmRouter,
        cache: ResponseCache,
        filler: BackgroundFiller,
        batch: int = 12,
        max_tokens: int = 900,
        timeout_s: float | None = None,  # None: each provider's own timeout
    ) -> None:
        self.router = router
        self.cache = cache
        self.filler = filler
        self.batch = max(batch, 1)
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s

    def explain(self, facts: Sequence[ExplainFacts], mode: str) -> list[str]:
        """One sentence per item, immediately: the cached model sentence where there is one, the
        template otherwise. Misses are queued for the background worker."""
        if mode == "off":
            raise ValueError("explanations are not produced in off mode")
        out: list[str] = []
        missing: list[ExplainFacts] = []
        for f in facts:
            cached = self.cache.get(f.key(mode))
            if cached:
                out.append(cached)
            else:
                out.append(f.template())
                if cached is None:  # an empty string is a remembered failure: keep the template
                    missing.append(f)
        for start in range(0, len(missing), self.batch):
            chunk = missing[start : start + self.batch]
            self.filler.submit(chunk[0].key(mode) + f"+{len(chunk)}", lambda c=chunk: self.fill(c, mode))
        return out

    def fill(self, facts: Sequence[ExplainFacts], mode: str) -> int:
        """Ask the model for one batch and cache what passes validation. Returns sentences cached."""
        todo = [f for f in facts if self.cache.get(f.key(mode)) is None]
        if not todo:
            return 0
        payload = [f.payload(n) for n, f in enumerate(todo, start=1)]
        request = ChatRequest(
            system=EXPLAIN_SYSTEM,
            messages=[
                Message(
                    "user",
                    f"Write one explanation for each of these {len(todo)} entries.\n"
                    + safety.data_block(payload),
                )
            ],
            json_mode=True,
            max_tokens=self.max_tokens,
            timeout_s=self.timeout_s,
        )
        try:
            reply = self.router.complete(request, mode=mode, purpose="explain")
        except LlmError:
            return 0  # the template stays; nothing is cached, so a later request tries again
        texts = _numbered(reply.text, "explanations")
        written = 0
        for n, f in enumerate(todo, start=1):
            sentence = safety.valid_sentence(texts.get(n))
            if sentence is not None and not sentence.endswith((".", "!", "?")):
                sentence += "."
            self.cache.put(f.key(mode), sentence or NEGATIVE)
            written += sentence is not None
        return written


@dataclass(frozen=True)
class BundleFacts:
    items: tuple[int, ...]  # anchor first
    titles: tuple[str, ...]
    categories: tuple[str, ...]

    def key(self, mode: str) -> str:
        return cache_key(
            "bundle", mode, prompt_hash(BUNDLE_PROMPT_VERSION, self.titles, self.categories), self.items
        )

    def payload(self, n: int) -> dict[str, Any]:
        return {
            "n": n,
            "products": [
                {"product": safety.clean_text(t), "category": safety.clean_text(c, safety.FIELD_CHARS)}
                for t, c in zip(self.titles, self.categories, strict=True)
            ],
        }


def bundle_facts(catalog: Catalog, items: Sequence[int]) -> BundleFacts:
    ids = tuple(int(i) for i in items)
    return BundleFacts(
        items=ids,
        titles=tuple(catalog.title[i] for i in ids),
        categories=tuple(catalog.cat_name.get(int(catalog.cat[i]), "") for i in ids),
    )


class BundleNamer:
    def __init__(
        self,
        router: LlmRouter,
        cache: ResponseCache,
        filler: BackgroundFiller,
        max_tokens: int = 300,
        timeout_s: float | None = None,
    ) -> None:
        self.router = router
        self.cache = cache
        self.filler = filler
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s

    def names(self, bundles: Sequence[BundleFacts], mode: str) -> list[str | None]:
        """A cached model name per bundle, or None where the caller should keep its own title.
        Misses are queued, all bundles of one response in a single call."""
        if mode == "off":
            raise ValueError("bundle names are not produced in off mode")
        out: list[str | None] = []
        missing: list[BundleFacts] = []
        for b in bundles:
            cached = self.cache.get(b.key(mode))
            out.append(cached or None)
            if cached is None:
                missing.append(b)
        if missing:
            self.filler.submit(missing[0].key(mode) + f"+{len(missing)}", lambda: self.fill(missing, mode))
        return out

    def fill(self, bundles: Sequence[BundleFacts], mode: str) -> int:
        todo = [b for b in bundles if self.cache.get(b.key(mode)) is None]
        if not todo:
            return 0
        payload = [b.payload(n) for n, b in enumerate(todo, start=1)]
        request = ChatRequest(
            system=BUNDLE_SYSTEM,
            messages=[
                Message("user", f"Name each of these {len(todo)} bundles.\n" + safety.data_block(payload))
            ],
            json_mode=True,
            max_tokens=self.max_tokens,
            timeout_s=self.timeout_s,
        )
        try:
            reply = self.router.complete(request, mode=mode, purpose="bundle_name")
        except LlmError:
            return 0
        texts = _numbered(reply.text, "names")
        written = 0
        for n, b in enumerate(todo, start=1):
            name = safety.valid_title(texts.get(n))
            self.cache.put(b.key(mode), name or NEGATIVE)
            written += name is not None
        return written
