"""The LLM layer assembled: registry, router, budgets, cache and the features built on them.

One `LlmLayer` exists per process. Building it touches no network and never fails because a key is
missing. Tests build one from a registry of fake providers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from reco.llm.assistant import Assistant
from reco.llm.budget import DailyBudget, RequestBudget
from reco.llm.cache import ResponseCache, SqliteStore
from reco.llm.light import BackgroundFiller, BundleNamer, Explainer
from reco.llm.registry import ProviderRegistry
from reco.llm.rerank import LlmReranker
from reco.llm.router import LlmRouter
from reco.llm.settings import LlmConfig, load_config

MODES = ("off", "light", "full")


class LlmLayer:
    def __init__(
        self,
        config: LlmConfig | None = None,
        registry: ProviderRegistry | None = None,
        *,
        secrets: Mapping[str, str] | None = None,
        state_dir: Path | None = None,
        filler: BackgroundFiller | None = None,
        default_mode: Callable[[], str] | None = None,
    ) -> None:
        """`state_dir` holds the persistent cache and the day's usage counters; None keeps both in
        memory only. `default_mode` is the LLM mode the re-ranker assumes for an engine call made
        outside a `rerank_scope`; left as None it is `off`, which is what the API uses."""
        self.config = config or (registry.config if registry is not None else load_config())
        self.registry = registry or ProviderRegistry(self.config, secrets=secrets)
        cfg = self.config
        caps = {
            pid: spec.daily_requests for pid, spec in cfg.providers.items() if spec.daily_requests is not None
        }
        self.budget = DailyBudget(
            cfg.day_requests,
            cfg.day_tokens,
            provider_requests=caps,
            path=(state_dir / "usage.json") if state_dir is not None else None,
        )
        store = None
        if state_dir is not None and cfg.cache_persist:
            try:
                store = SqliteStore(state_dir / "cache.sqlite")
            except Exception:  # an unwritable directory must not stop the API: memory cache only
                store = None
        self.cache = ResponseCache(cfg.cache_entries, cfg.cache_ttl_s, store)
        self.router = LlmRouter(self.registry, self.budget, cfg)
        light, full = cfg.light, cfg.full
        self.filler = filler or BackgroundFiller(
            int(light.get("background_workers", 1)), int(light.get("background_queue", 64))
        )
        self.explainer = Explainer(
            self.router,
            self.cache,
            self.filler,
            batch=int(light.get("explain_batch", 12)),
            max_tokens=int(light.get("explain_max_tokens", 900)),
        )
        self.namer = BundleNamer(
            self.router,
            self.cache,
            self.filler,
            max_tokens=int(light.get("bundle_max_tokens", 300)),
        )
        self.assistant = Assistant(
            self.router,
            max_tokens=int(full.get("assistant_max_tokens", 900)),
            history=int(full.get("assistant_history", 12)),
            message_chars=int(full.get("assistant_message_chars", 2000)),
        )
        self.reranker = LlmReranker(
            self.router,
            self.cache,
            top_n=int(full.get("rerank_top_n", 20)),
            max_tokens=int(full.get("rerank_max_tokens", 400)),
            timeout_s=float(full.get("rerank_timeout_s", 12)),
            history=int(full.get("rerank_history", 10)),
            default_mode=default_mode,
            shuffle=bool(full.get("rerank_shuffle", False)),
        )
        self.tool_result_items = int(full.get("tool_result_items", 8))

    def request_budget(self) -> RequestBudget:
        cfg = self.config
        return RequestBudget(
            max_llm_calls=cfg.request_llm_calls,
            max_tool_calls=cfg.request_tool_calls,
            max_tokens=cfg.request_tokens,
            deadline_s=cfg.request_deadline_s,
        )

    def status(self) -> dict[str, Any]:
        cfg = self.config
        return {
            "providers": self.registry.status(),
            "active_provider": self.router.active_provider(),
            "budgets": {
                **self.budget.snapshot(),
                "per_request": {
                    "max_llm_calls": cfg.request_llm_calls,
                    "max_tool_calls": cfg.request_tool_calls,
                    "max_total_tokens": cfg.request_tokens,
                    "deadline_s": cfg.request_deadline_s,
                },
            },
            "cache": {**self.cache.stats(), "pending_fills": self.filler.pending()},
            "calls": self.router.stats(),
        }

    def close(self) -> None:
        self.filler.close()
        self.cache.close()
        self.registry.close()
