"""The router: one `complete()` for every feature, with mode checks, budgets and provider fallback.

Every model call in the project goes through here. That is what makes three guarantees testable in
one place: `off` reaches no provider, `light` reaches none for the full-mode features, and the daily
budget bounds what the owner's keys can spend.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from reco.llm.budget import DailyBudget, RequestBudget
from reco.llm.providers import Provider
from reco.llm.registry import ProviderRegistry
from reco.llm.settings import LlmConfig
from reco.llm.types import (
    AllProvidersFailedError,
    AuthError,
    ChatRequest,
    ChatResponse,
    InvalidResponseError,
    LlmDisabledError,
    LlmError,
    LlmTimeoutError,
    NotConfiguredError,
    RateLimitError,
)

log = logging.getLogger("reco.llm")

# what each mode may do
LIGHT_PURPOSES = frozenset({"explain", "bundle_name", "health"})
FULL_PURPOSES = LIGHT_PURPOSES | {"assistant", "rerank", "persona"}


def allowed(mode: str, purpose: str) -> bool:
    if mode == "full":
        return purpose in FULL_PURPOSES
    if mode == "light":
        return purpose in LIGHT_PURPOSES
    return False


class LlmRouter:
    def __init__(
        self, registry: ProviderRegistry, budget: DailyBudget, config: LlmConfig | None = None
    ) -> None:
        self.registry = registry
        self.budget = budget
        self.config = config or registry.config
        self._lock = threading.Lock()
        self._cooldown: dict[str, float] = {}
        self.calls = 0
        self.failures = 0

    # ------------------------------------------------------------------ provider choice

    def _resting(self, provider: str) -> bool:
        with self._lock:
            until = self._cooldown.get(provider)
            if until is None:
                return False
            if time.monotonic() >= until:
                del self._cooldown[provider]
                return False
            return True

    def _rest(self, provider: str, seconds: float) -> None:
        with self._lock:
            self._cooldown[provider] = time.monotonic() + seconds

    def candidates(self, needs_tools: bool = False) -> list[str]:
        out = []
        for pid in self.registry.configured():
            if needs_tools and not self.config.providers[pid].supports_tools:
                continue
            if self._resting(pid) or not self.budget.provider_allowed(pid):
                continue
            out.append(pid)
        return out

    def active_provider(self) -> str | None:
        """The provider the next call would go to, or None when nothing is configured."""
        ready = self.candidates()
        if ready:
            return ready[0]
        configured = self.registry.configured()
        return configured[0] if configured else None

    # ------------------------------------------------------------------ the call

    def complete(
        self,
        request: ChatRequest,
        *,
        mode: str,
        purpose: str,
        provider: str | None = None,
        byok: Provider | None = None,
        request_budget: RequestBudget | None = None,
    ) -> ChatResponse:
        """Run one completion.

        `mode` is the session's LLM mode and `purpose` names the feature; a call the mode does not
        allow raises LlmDisabledError before any provider is looked at. `provider` pins one configured
        provider (no fallback). `byok` is an adapter built from a visitor's own key: it is used alone
        and does not draw on the owner's daily budget.
        """
        if not allowed(mode, purpose):
            raise LlmDisabledError("router", f"{purpose} is not available in {mode} mode")
        deadline_cut = False  # True when the request's own deadline, not the provider, set the timeout
        if request_budget is not None:
            request_budget.check_llm()
            remaining = request_budget.remaining_s()
            wanted = request.timeout_s or self.config.timeout_s
            deadline_cut = remaining < wanted
            request.timeout_s = max(min(wanted, remaining), 1.0)
        if request.max_tokens is None:
            request.max_tokens = self.config.max_tokens
        if request.temperature is None:
            request.temperature = self.config.temperature

        if byok is not None:
            response = self._call(byok, request, owner_key=False)
            if request_budget is not None:
                request_budget.spent(response.usage.total)
            return response

        if provider is not None:
            target = self.registry.get(provider)
            if target is None or not target.configured:
                raise NotConfiguredError(provider, "this provider has no key on the server")
            order = [provider]
        else:
            order = self.candidates(needs_tools=bool(request.tools))
            if not order:
                if not self.registry.configured():
                    raise NotConfiguredError("router", "no LLM provider is configured")
                raise AllProvidersFailedError([(p, "resting", None) for p in self.registry.configured()])

        attempts: list[tuple[str, str, int | None]] = []
        for pid in order[: self.config.max_attempts]:
            self.budget.reserve(pid)  # raises BudgetExceededError when the day's allowance is gone
            try:
                response = self._call(self.registry.providers[pid], request, owner_key=True)
            except LlmError as exc:
                attempts.append((pid, exc.kind, exc.status))
                # a rejected key, a used-up quota and a provider too slow to answer in time will all
                # fail the same way on the next call: rest the provider so that call goes elsewhere
                slow = isinstance(exc, LlmTimeoutError) and not deadline_cut
                if slow or isinstance(exc, AuthError | RateLimitError):
                    rest = self.config.cooldown_s
                    if isinstance(exc, RateLimitError) and exc.retry_after:
                        rest = min(max(exc.retry_after, 1.0), 3600.0)
                    self._rest(pid, rest)
                if not exc.retry_elsewhere:
                    raise
                continue
            if request_budget is not None:
                request_budget.spent(response.usage.total)
            return response
        raise AllProvidersFailedError(attempts)

    def _call(self, provider: Provider, request: ChatRequest, owner_key: bool) -> ChatResponse:
        with self._lock:
            self.calls += 1
        try:
            response = provider.chat(request)
        except LlmError as exc:
            with self._lock:
                self.failures += 1
            if owner_key:
                self.registry.note(provider.id, False, exc.status, type(exc).__name__, None)
            # the exception text is already scrubbed; it holds the provider, the kind and the status
            log.warning("llm call failed: %s", exc)
            raise
        if owner_key:
            self.budget.record_tokens(response.usage.total)
        if not response.text.strip() and not response.tool_calls and response.finish_reason != "refusal":
            # Nothing to use: typically a reasoning model that spent its whole token limit thinking.
            # It is a failure of this provider for this prompt, so the next provider gets the call.
            with self._lock:
                self.failures += 1
            empty = InvalidResponseError(provider.id, "the completion is empty", response.status)
            if owner_key:
                self.registry.note(provider.id, False, response.status, type(empty).__name__, None)
            log.warning("llm call failed: %s", empty)
            raise empty
        if owner_key:
            self.registry.note(provider.id, True, response.status, None, round(response.latency_ms, 1))
        return response

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {"calls": self.calls, "failures": self.failures, "resting": sorted(self._cooldown)}
