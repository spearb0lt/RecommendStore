"""The provider-neutral chat interface: messages, tools, requests, responses and typed errors.

Every adapter translates these shapes to and from one provider's wire format, so the features built
on top (explanations, bundle names, the assistant, the re-ranker) never see a provider.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["user", "assistant", "tool"]
FinishReason = Literal["stop", "length", "tool_calls", "refusal", "other"]
Mode = Literal["off", "light", "full"]


@dataclass(frozen=True)
class ToolSpec:
    """A function the model may ask to call. `parameters` is a JSON Schema object."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    """One conversation turn. The system prompt is not a message: it travels on the request, so
    untrusted text can never be placed in it by accident."""

    role: Role
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()  # assistant turns only
    tool_call_id: str | None = None  # tool turns only: the call this is the result of
    name: str | None = None  # tool turns only: the tool's name
    # The provider's own form of an assistant turn (reasoning blocks, thought signatures). It is sent
    # back unchanged, and only to the provider that produced it.
    raw: Any = None
    raw_provider: str | None = None


@dataclass
class ChatRequest:
    messages: list[Message]
    system: str | None = None
    tools: tuple[ToolSpec, ...] = ()
    json_mode: bool = False  # ask for a single JSON object (the prompt must also say so)
    json_schema: dict[str, Any] | None = None  # used by providers with schema-constrained output
    max_tokens: int | None = None
    temperature: float | None = None
    timeout_s: float | None = None
    model: str | None = None  # None means the provider's default model


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class ChatResponse:
    text: str
    provider: str
    model: str
    tool_calls: tuple[ToolCall, ...] = ()
    usage: Usage = field(default_factory=Usage)
    finish_reason: FinishReason = "stop"
    latency_ms: float = 0.0
    status: int | None = None  # HTTP status of the successful call
    raw: Any = None  # see Message.raw

    def as_message(self) -> Message:
        """The assistant turn to append to the conversation before the tool results."""
        return Message(
            role="assistant",
            content=self.text,
            tool_calls=self.tool_calls,
            raw=self.raw,
            raw_provider=self.provider,
        )


# --------------------------------------------------------------------------------------
# errors
# --------------------------------------------------------------------------------------


class LlmError(Exception):
    """Base class. The message is built from the provider id, the HTTP status and a scrubbed detail;
    it never contains a key, a header or a request URL."""

    kind = "error"
    retry_elsewhere = True  # the router may try the next provider

    def __init__(self, provider: str, detail: str = "", status: int | None = None) -> None:
        self.provider = provider
        self.status = status
        self.detail = detail
        bits = [f"{provider}: {self.kind}"]
        if status is not None:
            bits.append(f"HTTP {status}")
        if detail:
            bits.append(detail)
        super().__init__(" - ".join(bits))


class NotConfiguredError(LlmError):
    """The provider has no key (or base URL). Raised before any network call."""

    kind = "not configured"


class AuthError(LlmError):
    """401 or 403: the key was rejected or lacks access."""

    kind = "authentication failed"


class RateLimitError(LlmError):
    """429: too many requests, or a usage quota that resets."""

    kind = "rate limited"

    def __init__(
        self, provider: str, detail: str = "", status: int | None = None, retry_after: float | None = None
    ) -> None:
        super().__init__(provider, detail, status)
        self.retry_after = retry_after


class QuotaError(RateLimitError):
    """402: no credits, or billing is not set up for this key. Treated like a rate limit (the router
    rests the provider and moves on) but named for what it is."""

    kind = "no credits or billing not set up"


class BadRequestError(LlmError):
    """400, 404, 413, 422: the request was refused as malformed, or the model does not exist."""

    kind = "bad request"


class ProviderUnavailableError(LlmError):
    """5xx or a network failure before a response arrived."""

    kind = "unavailable"


class LlmTimeoutError(LlmError):
    kind = "timed out"


class InvalidResponseError(LlmError):
    """The provider answered 200 with something that is not a usable completion."""

    kind = "invalid response"


class BudgetExceededError(LlmError):
    """A per-day or per-request budget is used up. Not retried on another provider."""

    kind = "budget exhausted"
    retry_elsewhere = False


class LlmDisabledError(LlmError):
    """The session's LLM mode does not allow this call. Raised before any provider is touched."""

    kind = "disabled by mode"
    retry_elsewhere = False


class AllProvidersFailedError(LlmError):
    """Every provider that was tried failed. `attempts` lists (provider, error kind, status)."""

    kind = "all providers failed"
    retry_elsewhere = False

    def __init__(self, attempts: list[tuple[str, str, int | None]]) -> None:
        self.attempts = attempts
        summary = ", ".join(f"{p} ({k}{'' if s is None else f' {s}'})" for p, k, s in attempts)
        super().__init__("router", summary)
