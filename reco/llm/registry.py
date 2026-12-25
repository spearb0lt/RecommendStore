"""The provider registry: every provider in the config, whether it is configured, and its last
health-check result."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from reco.llm import redact
from reco.llm.providers import Provider, build_provider
from reco.llm.settings import LlmConfig
from reco.llm.types import ChatRequest, LlmError, Message

PING_PROMPT = "Reply with the single word: ok"


@dataclass
class Health:
    ok: bool
    checked_at: str
    latency_ms: float | None = None
    status: int | None = None  # HTTP status, when a response arrived
    error: str | None = None  # error class name, never provider text
    model: str | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


class ProviderRegistry:
    def __init__(
        self,
        config: LlmConfig,
        secrets: Mapping[str, str] | None = None,
        transports: Mapping[str, Any] | None = None,
        providers: Mapping[str, Provider] | None = None,
    ) -> None:
        """`secrets` defaults to the keys file. `transports` (provider id -> transport, or "*" for
        all) and `providers` (ready-made adapters, e.g. fakes) exist for tests."""
        if secrets is None:
            from reco.config import secrets as load_secrets

            secrets = load_secrets()
        redact.install_log_redaction()
        self.config = config
        self._secrets = secrets
        self._transports = dict(transports or {})
        self._lock = threading.Lock()
        self._health: dict[str, Health] = {}
        self.providers: dict[str, Provider] = {}
        for pid, spec in config.providers.items():
            if providers and pid in providers:
                self.providers[pid] = providers[pid]
            else:
                transport = self._transports.get(pid, self._transports.get("*"))
                self.providers[pid] = build_provider(spec, secrets, transport)
        self.order = config.ordered(secrets.get("LLM_PROVIDER"))

    # ------------------------------------------------------------------ lookup

    def get(self, provider_id: str) -> Provider | None:
        return self.providers.get(provider_id)

    def configured(self) -> list[str]:
        """Configured provider ids in fallback order."""
        return [p for p in self.order if self.providers[p].configured]

    def with_key(self, provider_id: str, api_key: str) -> Provider | None:
        """A one-off adapter that uses a visitor's own key. It is not kept anywhere: the key lives
        for the length of the request."""
        spec = self.config.providers.get(provider_id)
        if spec is None:
            return None
        if not spec.key_env:
            return None
        secrets = {
            name: self._secrets[name]
            for name in (*spec.account_env, *spec.base_url_env)
            if name in self._secrets
        }
        secrets[spec.key_env[0]] = api_key
        transport = self._transports.get(provider_id, self._transports.get("*"))
        return build_provider(spec, secrets, transport)

    # ------------------------------------------------------------------ status and health

    def status(self) -> list[dict[str, Any]]:
        with self._lock:
            health = dict(self._health)
        out = []
        for pid in self.order:
            p = self.providers[pid]
            spec = self.config.providers[pid]
            out.append(
                {
                    "id": pid,
                    "name": spec.name,
                    "configured": p.configured,
                    "default_model": spec.model,
                    "supports_tools": spec.supports_tools,
                    "local": spec.local,
                    "health": health[pid].to_json() if pid in health else None,
                }
            )
        return out

    def check(self, provider_id: str, timeout_s: float | None = None) -> Health:
        """Send one tiny prompt. The result holds the status and an error class, nothing else."""
        provider = self.providers[provider_id]
        now = datetime.now(UTC).isoformat(timespec="seconds")
        if not provider.configured:
            result = Health(ok=False, checked_at=now, error="NotConfiguredError", model=provider.model)
        else:
            request = ChatRequest(
                messages=[Message("user", PING_PROMPT)], max_tokens=32, temperature=0.0, timeout_s=timeout_s
            )
            try:
                response = provider.chat(request)
                result = Health(
                    ok=True,
                    checked_at=now,
                    latency_ms=round(response.latency_ms, 1),
                    status=response.status,
                    model=response.model,
                )
            except LlmError as exc:
                result = Health(
                    ok=False,
                    checked_at=now,
                    status=exc.status,
                    error=type(exc).__name__,
                    model=provider.model,
                )
        with self._lock:
            self._health[provider_id] = result
        return result

    def note(
        self, provider_id: str, ok: bool, status: int | None, error: str | None, latency_ms: float | None
    ) -> None:
        """Record the outcome of a real call as the provider's latest health."""
        now = datetime.now(UTC).isoformat(timespec="seconds")
        model = self.providers[provider_id].model if provider_id in self.providers else None
        with self._lock:
            self._health[provider_id] = Health(ok, now, latency_ms, status, error, model)

    def close(self) -> None:
        for p in self.providers.values():
            p.close()
