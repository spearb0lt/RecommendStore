"""Provider adapters. `build_provider` turns one entry of configs/llm.yaml into an adapter."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from reco.llm.providers.base import Provider
from reco.llm.settings import ProviderSpec


def build_provider(spec: ProviderSpec, secrets: Mapping[str, str], transport: Any = None) -> Provider:
    """Create the adapter for `spec`. `transport` replaces the network in tests: an httpx transport
    for the HTTP adapters, an SDK HTTP client for Anthropic."""
    if spec.adapter == "openai_compat":
        from reco.llm.providers.openai_compat import OpenAICompatProvider

        return OpenAICompatProvider(spec, secrets, transport)
    if spec.adapter == "gemini":
        from reco.llm.providers.gemini import GeminiProvider

        return GeminiProvider(spec, secrets, transport)
    if spec.adapter == "cloudflare":
        from reco.llm.providers.cloudflare import CloudflareProvider

        return CloudflareProvider(spec, secrets, transport)
    if spec.adapter == "ollama":
        from reco.llm.providers.ollama import OllamaProvider

        return OllamaProvider(spec, secrets, transport)
    if spec.adapter == "anthropic":
        from reco.llm.providers.anthropic_sdk import AnthropicProvider

        return AnthropicProvider(spec, secrets, http_client=transport)
    raise ValueError(f"unknown adapter: {spec.adapter}")


__all__ = ["Provider", "build_provider"]
