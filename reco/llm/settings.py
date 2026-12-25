"""Loading `configs/llm.yaml` into typed settings. Defaults live in the YAML file, not here."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from reco import config

ADAPTERS = ("openai_compat", "gemini", "anthropic", "cloudflare", "ollama")

# The fifteen providers the owner's keys file names. The config must define every one of them, so a
# provider can be unconfigured but never missing.
PROVIDER_IDS = (
    "groq",
    "google",
    "huggingface",
    "openrouter",
    "cloudflare",
    "ollama",
    "openai",
    "anthropic",
    "mistral",
    "deepseek",
    "together",
    "cerebras",
    "sambanova",
    "xai",
    "fireworks",
)


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    name: str
    adapter: str
    model: str
    base_url: str = ""
    key_env: tuple[str, ...] = ()
    account_env: tuple[str, ...] = ()
    base_url_env: tuple[str, ...] = ()
    local: bool = False
    supports_tools: bool = True
    json_mode: bool = True
    send_temperature: bool = True
    max_tokens_param: str = "max_tokens"
    max_tokens_floor: int = 0
    timeout_s: float = 20.0
    max_retries: int = 0
    daily_requests: int | None = None
    force_ipv4: bool = False
    extra_body: dict[str, Any] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LlmConfig:
    providers: dict[str, ProviderSpec]
    order: tuple[str, ...]
    timeout_s: float
    max_tokens: int
    temperature: float
    max_attempts: int
    cooldown_s: float
    day_requests: int
    day_tokens: int
    request_llm_calls: int
    request_tool_calls: int
    request_tokens: int
    request_deadline_s: float
    cache_entries: int
    cache_ttl_s: float
    cache_persist: bool
    light: dict[str, Any]
    full: dict[str, Any]

    def ordered(self, preferred: str | None = None) -> list[str]:
        """Provider ids in fallback order, with `preferred` (LLM_PROVIDER) moved to the front."""
        order = [p for p in self.order if p in self.providers]
        order += [p for p in self.providers if p not in order]
        pref = (preferred or "").strip().lower()
        pref = ALIASES.get(pref, pref)
        if pref in self.providers:
            order.remove(pref)
            order.insert(0, pref)
        return order


# other names people write for a provider in LLM_PROVIDER
ALIASES = {
    "gemini": "google",
    "hf": "huggingface",
    "hugging_face": "huggingface",
    "workers-ai": "cloudflare",
    "workersai": "cloudflare",
    "claude": "anthropic",
    "grok": "xai",
    "x.ai": "xai",
    "togetherai": "together",
    "fireworksai": "fireworks",
}


def _tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(str(v) for v in value)


def parse_config(doc: dict[str, Any]) -> LlmConfig:
    defaults = doc.get("defaults") or {}
    timeout_s = float(defaults.get("timeout_s", 20))
    force_ipv4 = bool(defaults.get("force_ipv4", False))
    providers: dict[str, ProviderSpec] = {}
    for pid, p in (doc.get("providers") or {}).items():
        adapter = p.get("adapter", "openai_compat")
        if adapter not in ADAPTERS:
            raise ValueError(f"provider {pid}: unknown adapter {adapter}")
        if not p.get("model"):
            raise ValueError(f"provider {pid}: a default model is required")
        providers[pid] = ProviderSpec(
            id=pid,
            name=p.get("name", pid),
            adapter=adapter,
            model=str(p["model"]),
            base_url=str(p.get("base_url", "")).rstrip("/"),
            key_env=_tuple(p.get("key_env")),
            account_env=_tuple(p.get("account_env")),
            base_url_env=_tuple(p.get("base_url_env")),
            local=bool(p.get("local", False)),
            supports_tools=bool(p.get("supports_tools", True)),
            json_mode=bool(p.get("json_mode", True)),
            send_temperature=bool(p.get("send_temperature", True)),
            max_tokens_param=str(p.get("max_tokens_param", "max_tokens")),
            max_tokens_floor=int(p.get("max_tokens_floor", 0)),
            timeout_s=float(p.get("timeout_s", timeout_s)),
            max_retries=int(p.get("max_retries", 0)),
            daily_requests=None if p.get("daily_requests") is None else int(p["daily_requests"]),
            force_ipv4=bool(p.get("force_ipv4", force_ipv4)),
            extra_body=dict(p.get("extra_body") or {}),
            options=dict(p.get("options") or {}),
        )
    missing = [p for p in PROVIDER_IDS if p not in providers]
    if missing:
        raise ValueError(f"llm config: providers missing from the file: {', '.join(missing)}")
    order = _tuple(doc.get("order"))
    unknown = [p for p in order if p not in providers]
    if unknown:
        raise ValueError(f"llm config: unknown providers in order: {', '.join(unknown)}")
    router = doc.get("router") or {}
    budgets = doc.get("budgets") or {}
    per_day = budgets.get("per_day") or {}
    per_request = budgets.get("per_request") or {}
    cache = doc.get("cache") or {}
    return LlmConfig(
        providers=providers,
        order=order,
        timeout_s=timeout_s,
        max_tokens=int(defaults.get("max_tokens", 512)),
        temperature=float(defaults.get("temperature", 0.2)),
        max_attempts=max(int(router.get("max_attempts", 3)), 1),
        cooldown_s=float(router.get("cooldown_s", 120)),
        day_requests=int(per_day.get("requests", 600)),
        day_tokens=int(per_day.get("tokens", 600_000)),
        request_llm_calls=int(per_request.get("max_llm_calls", 5)),
        request_tool_calls=int(per_request.get("max_tool_calls", 8)),
        request_tokens=int(per_request.get("max_total_tokens", 30_000)),
        request_deadline_s=float(per_request.get("deadline_s", 60)),
        cache_entries=int(cache.get("max_entries", 5000)),
        cache_ttl_s=float(cache.get("ttl_days", 30)) * 86_400.0,
        cache_persist=bool(cache.get("persist", True)),
        light=dict(doc.get("light") or {}),
        full=dict(doc.get("full") or {}),
    )


def load_config(path: Path | None = None) -> LlmConfig:
    path = Path(path or config.CONFIGS / "llm.yaml")
    return parse_config(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
