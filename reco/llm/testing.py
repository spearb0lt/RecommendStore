"""Stand-ins for a real provider: a scripted, counting provider and a layer built around such fakes.

Used by the test suite and by anyone who wants to exercise the LLM features with no network and no
key. Nothing here is imported by the serving path.
"""

from __future__ import annotations

import copy
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

from reco.llm.layer import LlmLayer
from reco.llm.light import BackgroundFiller, InlineFiller
from reco.llm.providers.base import Provider
from reco.llm.registry import ProviderRegistry
from reco.llm.settings import LlmConfig, ProviderSpec, load_config
from reco.llm.types import ChatRequest, ChatResponse, ToolCall, Usage

Step = Any  # a str, a ChatResponse, a list of ToolCall, an exception, or a callable returning one of them


class FakeProvider(Provider):
    """A provider that answers from a script and records every request it receives.

    `script` is one step or a list of steps. Each call consumes the next step; the last one repeats.
    A step is the reply text, a ready `ChatResponse`, a list of `ToolCall` (the model asks for tools),
    an exception instance (raised), or a callable taking the request and returning any of those.
    """

    def __init__(
        self,
        provider_id: str = "groq",
        script: Step | Sequence[Step] = "ok",
        *,
        configured: bool = True,
        model: str = "fake-model",
        supports_tools: bool = True,
        tokens: tuple[int, int] = (10, 5),
        spec: ProviderSpec | None = None,
    ) -> None:
        spec = spec or ProviderSpec(
            id=provider_id, name=provider_id.title(), adapter="openai_compat", model=model
        )
        super().__init__(replace(spec, supports_tools=supports_tools), {})
        self._configured = configured
        self._script = list(script) if isinstance(script, list | tuple) else [script]
        self._tokens = tokens
        self._lock = threading.Lock()
        self.calls: list[ChatRequest] = []

    @property
    def configured(self) -> bool:
        return self._configured

    @property
    def missing(self) -> list[str]:
        return [] if self._configured else ["FAKE_API_KEY"]

    @property
    def call_count(self) -> int:
        return len(self.calls)

    def _chat(self, request: ChatRequest) -> ChatResponse:
        with self._lock:
            self.calls.append(copy.deepcopy(request))
            step = self._script[min(len(self.calls), len(self._script)) - 1]
        if callable(step):
            step = step(request)
        if isinstance(step, BaseException):
            raise step
        if isinstance(step, ChatResponse):
            return step
        usage = Usage(*self._tokens)
        if isinstance(step, list | tuple) and step and all(isinstance(c, ToolCall) for c in step):
            return ChatResponse(
                "", self.id, self.model, tuple(step), usage, finish_reason="tool_calls", status=200
            )
        return ChatResponse(str(step), self.id, self.model, usage=usage, status=200)


def fake_registry(
    providers: Mapping[str, Provider] | Sequence[Provider],
    config: LlmConfig | None = None,
    secrets: Mapping[str, str] | None = None,
) -> ProviderRegistry:
    """A registry of all fifteen providers in which the given ones are fakes. The rest are the real
    adapters built without any key, so they report "not configured" and can never be called."""
    if not isinstance(providers, Mapping):
        providers = {p.id: p for p in providers}
    return ProviderRegistry(config or load_config(), secrets=dict(secrets or {}), providers=providers)


def fake_layer(
    providers: Mapping[str, Provider] | Sequence[Provider],
    config: LlmConfig | None = None,
    *,
    filler: BackgroundFiller | None = None,
    default_mode: Callable[[], str] | None = None,
    **kwargs: Any,
) -> LlmLayer:
    """An `LlmLayer` over fake providers. Cache fills run inline unless a filler is given, and nothing
    is written to disk unless `state_dir` is passed."""
    config = config or load_config()
    return LlmLayer(
        config,
        fake_registry(providers, config),
        filler=filler or InlineFiller(),
        default_mode=default_mode,
        **kwargs,
    )
