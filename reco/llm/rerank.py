"""Full mode: an LLM re-ranker over the head of a candidate pool.

It has the same signature as the rule-based re-rankers in `reco.rerank.rules` and is registered next
to them under the name `llm`, so a policy opts in by listing it. No default policy does.

Cost and safety bounds:

- it runs only when the request's LLM mode is `full`; otherwise it returns its input untouched and
  makes no call;
- it sees only the top `top_n` candidates and makes at most one model call per request, with a short
  timeout; results are cached by shopper history and candidate set;
- candidates are shown to the model under local numbers, never ids, and product text is fenced as
  data. `shuffle` decides the order they are shown in: the incoming rank, or a fixed shuffle that
  hides it (Hou et al., ECIR 2024: LLM rankers are biased by the order of items in the prompt). The
  default comes from configs/llm.yaml, which records the measurement behind it;
- the answer is forced to be a permutation of the candidates it was given: unknown or repeated
  numbers are dropped and anything left out keeps its original order. Positions keep their scores,
  so the exploration layer downstream sees the same non-increasing score vector;
- any failure (provider error, budget, unusable answer) returns the input order.
"""

from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import Callable, Iterator, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from reco.llm import safety
from reco.llm.cache import ResponseCache, cache_key, prompt_hash
from reco.llm.router import LlmRouter
from reco.llm.types import ChatRequest, LlmError, Message
from reco.serving.catalog import Catalog

log = logging.getLogger("reco.llm")

NAME = "llm"
PROMPT_VERSION = "rerank-v1"

SYSTEM = (
    "You re-rank product candidates for one shopper of an online store. You are given the products the "
    "shopper interacted with recently and a numbered list of candidates. Order the candidates from the one "
    "this shopper is most likely to want next to the least likely. Judge by how well each candidate fits "
    "the shopper's recent products; do not favour a candidate because it is listed early or is well known.\n"
    + safety.DATA_RULE
    + '\nAnswer with one JSON object and nothing else: {"order": [3, 1, 2]} listing every candidate number '
    "exactly once."
)


@dataclass
class RerankScope:
    """Request-scoped facts the re-ranker needs and the engine's re-ranker context does not carry."""

    mode: str
    history: list[int] = field(default_factory=list)


_scope: ContextVar[RerankScope | None] = ContextVar("llm_rerank_scope", default=None)


@contextlib.contextmanager
def rerank_scope(mode: str, history: Sequence[int] = ()) -> Iterator[None]:
    """Make the session's LLM mode and the shopper's history visible to the re-ranker for the
    recommendation calls made inside the block (same thread)."""
    token = _scope.set(RerankScope(mode=mode, history=[int(i) for i in history]))
    try:
        yield
    finally:
        _scope.reset(token)


@dataclass
class RerankOutcome:
    order: list[int]  # the candidates, re-ordered (always a permutation of the input)
    applied: bool  # False when the input order was returned
    cached: bool = False
    provider: str | None = None
    reason: str | None = None  # why it was not applied


class LlmReranker:
    def __init__(
        self,
        router: LlmRouter,
        cache: ResponseCache | None = None,
        top_n: int = 20,
        max_tokens: int = 400,
        timeout_s: float = 12.0,
        history: int = 10,
        default_mode: Callable[[], str] | None = None,
        shuffle: bool = False,
    ) -> None:
        self.router = router
        self.shuffle = shuffle
        self.cache = cache
        self.top_n = max(int(top_n), 2)
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.history = history
        self.default_mode = default_mode or (lambda: "off")
        self.applied = 0
        self.skipped = 0

    # ------------------------------------------------------------------ the re-ranker signature

    def __call__(
        self, ids: np.ndarray, scores: np.ndarray, catalog: Catalog, ctx: dict
    ) -> tuple[np.ndarray, np.ndarray]:
        scope = _scope.get()
        mode = scope.mode if scope is not None else str(ctx.get("llm_mode") or self.default_mode())
        history = scope.history if scope is not None else list(ctx.get("seed_items") or [])
        if mode != "full" or len(ids) < 3:
            return ids, scores
        head = [int(i) for i in ids[: self.top_n]]
        outcome = self.rerank(head, history, catalog, mode=mode)
        if not outcome.applied:
            return ids, scores
        out = ids.copy()
        out[: len(head)] = np.asarray(outcome.order, dtype=ids.dtype)
        return out, scores  # positions keep their scores; items move

    # ------------------------------------------------------------------ the work

    def rerank(
        self,
        candidates: Sequence[int],
        history: Sequence[int],
        catalog: Catalog,
        *,
        mode: str,
        shuffle: bool | None = None,
    ) -> RerankOutcome:
        """Re-order `candidates` for a shopper with `history`. Never raises; never returns anything
        but a permutation of `candidates`. `shuffle=None` uses the configured default."""
        shuffle = self.shuffle if shuffle is None else shuffle
        cands = [int(c) for c in candidates if catalog.valid(c)]
        if len(cands) != len(candidates) or len(set(cands)) != len(cands) or len(cands) < 2:
            self.skipped += 1
            return RerankOutcome(list(candidates), False, reason="invalid candidates")
        recent = [int(h) for h in history if catalog.valid(h)][-self.history :]
        shown = list(cands)
        if shuffle:
            # a fixed shuffle per candidate set: reproducible, and unrelated to the incoming rank
            seed = int(prompt_hash("shuffle", sorted(cands), recent)[:12], 16)
            np.random.default_rng(seed).shuffle(shown)
        key = cache_key("rerank", mode, prompt_hash(PROMPT_VERSION, recent, shuffle), shown)
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit:
                try:
                    order = safety.permutation_of(cands, json.loads(hit))
                except ValueError:
                    order = None
                if order is not None:
                    self.applied += 1
                    return RerankOutcome(order, True, cached=True)
        request = ChatRequest(
            system=SYSTEM,
            messages=[Message("user", self.prompt(shown, recent, catalog))],
            json_mode=True,
            max_tokens=self.max_tokens,
            timeout_s=self.timeout_s,
            temperature=0.0,
        )
        try:
            reply = self.router.complete(request, mode=mode, purpose="rerank")
        except LlmError as exc:
            self.skipped += 1
            return RerankOutcome(cands, False, reason=type(exc).__name__)
        doc = safety.parse_json_object(reply.text) or {}
        proposed = doc.get("order")
        if not isinstance(proposed, list) or not proposed:
            self.skipped += 1
            return RerankOutcome(cands, False, provider=reply.provider, reason="unusable answer")
        # the model answers in local numbers; anything that is not one of them is ignored
        numbers = safety.mentioned_of(range(1, len(shown) + 1), proposed)
        if len(numbers) < max(2, len(shown) // 2):
            self.skipped += 1
            return RerankOutcome(
                cands, False, provider=reply.provider, reason="answer names too few candidates"
            )
        # candidates the model left out keep the order they came in, not the shuffled one
        order = safety.permutation_of(cands, [shown[n - 1] for n in numbers])
        if self.cache is not None:
            self.cache.put(key, json.dumps(order))
        self.applied += 1
        return RerankOutcome(order, True, provider=reply.provider)

    def prompt(self, shown: Sequence[int], recent: Sequence[int], catalog: Catalog) -> str:
        def row(item: int) -> dict[str, Any]:
            return {
                "title": safety.clean_text(catalog.title[item], 110),
                "category": safety.clean_text(
                    catalog.cat_name.get(int(catalog.cat[item]), ""), safety.FIELD_CHARS
                ),
            }

        payload = {
            "shopper_recent_products": [row(i) for i in recent],
            "candidates": [{"n": n, **row(i)} for n, i in enumerate(shown, start=1)],
        }
        return f"Re-rank the {len(shown)} candidates for this shopper.\n" + safety.data_block(payload)


def register(reranker: LlmReranker) -> None:
    """Make the re-ranker available to policies under the name `llm`."""
    from reco.rerank.rules import RERANKERS

    RERANKERS[NAME] = reranker


def unregister() -> None:
    from reco.rerank.rules import RERANKERS

    RERANKERS.pop(NAME, None)
