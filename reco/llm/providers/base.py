"""What every provider adapter shares: credentials, the HTTP plumbing and error mapping."""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

import httpx

from reco.llm import redact
from reco.llm.settings import ProviderSpec
from reco.llm.types import (
    AuthError,
    BadRequestError,
    ChatRequest,
    ChatResponse,
    InvalidResponseError,
    LlmError,
    LlmTimeoutError,
    Message,
    NotConfiguredError,
    ProviderUnavailableError,
    QuotaError,
    RateLimitError,
    ToolCall,
)

USER_AGENT = "recommendstore-llm/1"


def first_value(secrets: Mapping[str, str], names: tuple[str, ...]) -> str | None:
    for name in names:
        value = (secrets.get(name) or "").strip()
        if value:
            return value
    return None


class Provider(ABC):
    """One LLM provider. Construction never touches the network and never fails for a missing key:
    an unconfigured provider exists, reports `configured == False`, and raises NotConfiguredError
    from `chat()` before any request is built."""

    def __init__(self, spec: ProviderSpec, secrets: Mapping[str, str]) -> None:
        self.spec = spec
        self.id = spec.id
        self.name = spec.name
        self.model = spec.model
        self._key = first_value(secrets, spec.key_env)
        redact.register_secret(self._key)
        redact.install_log_redaction()  # idempotent; HTTP client libraries log request URLs

    # ------------------------------------------------------------------ status

    @property
    def configured(self) -> bool:
        return self._key is not None

    @property
    def missing(self) -> list[str]:
        """Names (never values) of the settings this provider still needs."""
        return [] if self.configured else [" or ".join(self.spec.key_env)]

    # ------------------------------------------------------------------ the call

    def chat(self, request: ChatRequest) -> ChatResponse:
        if not self.configured:
            raise NotConfiguredError(self.id, "set " + ", ".join(self.missing))
        t0 = time.perf_counter()
        response = self._chat(request)
        response.latency_ms = (time.perf_counter() - t0) * 1000.0
        return response

    @abstractmethod
    def _chat(self, request: ChatRequest) -> ChatResponse: ...

    def close(self) -> None:  # noqa: B027 - optional hook; most adapters hold nothing to release
        pass

    def forget_key(self) -> None:
        """Release a visitor's own key once the request that carried it is over."""
        redact.forget_secret(self._key)
        self._key = None
        self.close()

    # ------------------------------------------------------------------ shared helpers

    def max_tokens(self, request: ChatRequest, default: int = 512) -> int:
        return max(int(request.max_tokens or default), self.spec.max_tokens_floor)

    def timeout(self, request: ChatRequest) -> float:
        return float(request.timeout_s or self.spec.timeout_s)

    def own_raw(self, message: Message) -> Any:
        """The provider-native form of an assistant turn, if this provider produced it."""
        return message.raw if message.raw is not None and message.raw_provider == self.id else None


class HttpProvider(Provider):
    """A provider reached with plain HTTPS and JSON."""

    def __init__(
        self, spec: ProviderSpec, secrets: Mapping[str, str], transport: httpx.BaseTransport | None = None
    ) -> None:
        super().__init__(spec, secrets)
        if transport is None and spec.force_ipv4:
            # binding the socket to an IPv4 address keeps the client off a broken IPv6 route
            transport = httpx.HTTPTransport(local_address="0.0.0.0")
        # Redirects are never followed, so an Authorization header cannot be replayed to another host.
        self._client = httpx.Client(
            transport=transport,
            follow_redirects=False,
            headers={"user-agent": USER_AGENT, "accept": "application/json"},
        )

    def close(self) -> None:
        self._client.close()

    def post_json(
        self, url: str, headers: dict[str, str], body: dict[str, Any], timeout: float
    ) -> tuple[int, dict[str, Any]]:
        resp = self._send("POST", url, headers, body, timeout)
        if resp.status_code >= 400:
            raise self.error_for(resp.status_code, _json_or_none(resp), resp.headers)
        data = _json_or_none(resp)
        if not isinstance(data, dict):
            raise InvalidResponseError(self.id, "the response body is not a JSON object", resp.status_code)
        return resp.status_code, data

    def get_json(self, url: str, headers: dict[str, str], timeout: float) -> tuple[int, Any]:
        resp = self._send("GET", url, headers, None, timeout)
        if resp.status_code >= 400:
            raise self.error_for(resp.status_code, _json_or_none(resp), resp.headers)
        return resp.status_code, _json_or_none(resp)

    def _send(
        self, method: str, url: str, headers: dict[str, str], body: dict[str, Any] | None, timeout: float
    ) -> httpx.Response:
        """One request. A transport failure becomes a typed error that is raised after the `except`
        block has ended, so the HTTP client's exception (which references the request and its
        headers) is neither the cause nor the context of what the caller sees."""
        failure: LlmError
        try:
            return self._client.request(method, url, headers=headers, json=body, timeout=timeout)
        except httpx.TimeoutException:
            failure = LlmTimeoutError(self.id, f"no response within {timeout:g} s")
        except httpx.HTTPError as exc:
            # only the class name: the exception text can hold the URL
            failure = ProviderUnavailableError(self.id, f"network error ({type(exc).__name__})")
        raise failure

    def error_for(self, status: int, body: Any, headers: Mapping[str, str] | None = None) -> LlmError:
        return error_for_status(self.id, status, error_detail(body), headers)


def _json_or_none(resp: httpx.Response) -> Any:
    try:
        return resp.json()
    except (ValueError, UnicodeDecodeError):
        return None


def error_detail(body: Any) -> str:
    """The provider's own description of an error, wherever its format keeps it."""
    if not isinstance(body, dict):
        return ""
    err = body.get("error")
    if isinstance(err, dict):
        for key in ("message", "code", "type", "status"):
            if isinstance(err.get(key), str) and err[key]:
                return err[key]
    if isinstance(err, str):
        return err
    errors = body.get("errors")
    if isinstance(errors, list) and errors and isinstance(errors[0], dict):
        return str(errors[0].get("message") or errors[0].get("code") or "")
    for key in ("detail", "message"):
        if isinstance(body.get(key), str):
            return body[key]
    return ""


def retry_after(headers: Mapping[str, str] | None) -> float | None:
    raw = (headers or {}).get("retry-after")
    try:
        return max(float(raw), 0.0) if raw is not None else None
    except (TypeError, ValueError):
        return None


def error_for_status(
    provider: str, status: int, detail: str = "", headers: Mapping[str, str] | None = None
) -> LlmError:
    """Map an HTTP status to a typed error. Authentication failures carry no provider text at all:
    several providers echo part of the rejected key in that message."""
    if status in (401, 403):
        return AuthError(provider, "", status)
    clean = redact.scrub(detail)
    if status == 402:
        return QuotaError(provider, clean, status)
    if status == 429:
        return RateLimitError(provider, clean, status, retry_after(headers))
    if status in (408, 504):
        return LlmTimeoutError(provider, clean, status)
    if status >= 500:
        return ProviderUnavailableError(provider, clean, status)
    return BadRequestError(provider, clean, status)


def parse_arguments(provider: str, raw: Any) -> dict[str, Any]:
    """Tool-call arguments arrive as a JSON string from most providers and as an object from some."""
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except ValueError:
            raise InvalidResponseError(provider, "tool-call arguments are not valid JSON") from None
        if isinstance(value, dict):
            return value
    raise InvalidResponseError(provider, "tool-call arguments are not a JSON object")


def openai_tools(request: ChatRequest) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
        }
        for t in request.tools
    ]


def openai_messages(
    request: ChatRequest, provider: str | None = None, echo_keys: tuple[str, ...] = ()
) -> list[dict[str, Any]]:
    """The conversation in OpenAI chat-completions form. `echo_keys` names fields of an assistant
    message that go back to the provider that produced them (DeepSeek's `reasoning_content`)."""
    out: list[dict[str, Any]] = []
    if request.system:
        out.append({"role": "system", "content": request.system})
    for m in request.messages:
        if m.role == "tool":
            out.append({"role": "tool", "tool_call_id": m.tool_call_id or "", "content": m.content})
        elif m.role == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": m.content or ""}
            if m.tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                    }
                    for c in m.tool_calls
                ]
            if isinstance(m.raw, dict) and m.raw_provider == provider:
                for key in echo_keys:
                    if m.raw.get(key) is not None:
                        msg[key] = m.raw[key]
            out.append(msg)
        else:
            out.append({"role": "user", "content": m.content})
    return out


def text_of(content: Any) -> str:
    """Message content as text: a string, or a list of typed parts of which the text ones count."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") in (None, "text", "output_text"):
                parts.append(str(part.get("text") or ""))
        return "".join(parts)
    return ""


def parse_openai_message(provider: str, choice: dict[str, Any]) -> tuple[str, tuple[ToolCall, ...], str]:
    """Text, tool calls and normalised finish reason from one OpenAI-style choice."""
    message = choice.get("message")
    if not isinstance(message, dict):
        raise InvalidResponseError(provider, "the response has no message")
    calls = []
    for i, call in enumerate(message.get("tool_calls") or []):
        fn = call.get("function") if isinstance(call, dict) else None
        if not isinstance(fn, dict) or not fn.get("name"):
            raise InvalidResponseError(provider, "a tool call has no function name")
        calls.append(
            ToolCall(
                id=str(call.get("id") or f"call_{i}"),
                name=str(fn["name"]),
                arguments=parse_arguments(provider, fn.get("arguments")),
            )
        )
    reason = str(choice.get("finish_reason") or "stop")
    if calls:
        finish = "tool_calls"
    elif reason == "length":
        finish = "length"
    elif reason == "content_filter":
        finish = "refusal"
    elif reason in ("stop", "tool_calls", "function_call"):
        finish = "stop"
    else:
        finish = "other"
    return text_of(message.get("content")), tuple(calls), finish
