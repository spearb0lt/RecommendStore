"""Cost controls: a per-day budget shared by every feature, and a per-request budget for tool loops.

The day is a UTC calendar day. Counters live in memory and are optionally mirrored to a small JSON
file so a restart does not hand out a second day's allowance.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from reco.llm.types import BudgetExceededError


def _today() -> str:
    return datetime.now(UTC).date().isoformat()


class DailyBudget:
    def __init__(
        self,
        max_requests: int,
        max_tokens: int,
        provider_requests: dict[str, int] | None = None,
        path: Path | None = None,
        clock=_today,
    ) -> None:
        self.max_requests = max_requests
        self.max_tokens = max_tokens
        self.provider_requests = dict(provider_requests or {})
        self._path = path
        self._clock = clock
        self._lock = threading.Lock()
        self._day = clock()
        self._requests = 0
        self._tokens = 0
        self._by_provider: dict[str, int] = {}
        self._load()

    # ------------------------------------------------------------------ persistence

    def _load(self) -> None:
        if self._path is None or not self._path.is_file():
            return
        try:
            doc = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if doc.get("day") == self._day:
            self._requests = int(doc.get("requests", 0))
            self._tokens = int(doc.get("tokens", 0))
            self._by_provider = {str(k): int(v) for k, v in (doc.get("by_provider") or {}).items()}

    def _save(self) -> None:
        if self._path is None:
            return
        doc = {
            "day": self._day,
            "requests": self._requests,
            "tokens": self._tokens,
            "by_provider": self._by_provider,
        }
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(json.dumps(doc), encoding="utf-8")
            tmp.replace(self._path)
        except OSError:
            pass  # the budget still holds in memory

    def _roll(self) -> None:
        day = self._clock()
        if day != self._day:
            self._day, self._requests, self._tokens, self._by_provider = day, 0, 0, {}

    # ------------------------------------------------------------------ use

    def exhausted(self) -> bool:
        with self._lock:
            self._roll()
            return self._requests >= self.max_requests or self._tokens >= self.max_tokens

    def provider_allowed(self, provider: str) -> bool:
        cap = self.provider_requests.get(provider)
        if cap is None:
            return True
        with self._lock:
            self._roll()
            return self._by_provider.get(provider, 0) < cap

    def reserve(self, provider: str) -> None:
        """Count one request before it is sent, so concurrent callers cannot overshoot the cap."""
        with self._lock:
            self._roll()
            if self._requests >= self.max_requests or self._tokens >= self.max_tokens:
                raise BudgetExceededError("budget", "the daily LLM budget is used up")
            self._requests += 1
            self._by_provider[provider] = self._by_provider.get(provider, 0) + 1
            self._save()

    def record_tokens(self, tokens: int) -> None:
        with self._lock:
            self._roll()
            self._tokens += max(int(tokens), 0)
            self._save()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._roll()
            return {
                "day": self._day,
                "requests_used": self._requests,
                "requests_limit": self.max_requests,
                "tokens_used": self._tokens,
                "tokens_limit": self.max_tokens,
                "by_provider": dict(self._by_provider),
            }


@dataclass
class RequestBudget:
    """Limits for one user-facing request that may make several model calls (an assistant turn)."""

    max_llm_calls: int
    max_tool_calls: int
    max_tokens: int
    deadline_s: float
    llm_calls: int = 0
    tool_calls: int = 0
    tokens: int = 0
    started: float = field(default_factory=time.monotonic)

    def remaining_s(self) -> float:
        return self.deadline_s - (time.monotonic() - self.started)

    def can_call_llm(self) -> bool:
        return (
            self.llm_calls < self.max_llm_calls and self.tokens < self.max_tokens and self.remaining_s() > 0
        )

    def can_call_tool(self) -> bool:
        return self.tool_calls < self.max_tool_calls

    def check_llm(self) -> None:
        if not self.can_call_llm():
            raise BudgetExceededError("budget", "the per-request LLM budget is used up")

    def spent(self, tokens: int) -> None:
        self.llm_calls += 1
        self.tokens += max(int(tokens), 0)
