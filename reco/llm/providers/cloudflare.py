"""Cloudflare Workers AI through the native `ai/run` endpoint.

Needs two settings: an API token and the account id, which is part of the URL. Newer models answer
in OpenAI form (`result.choices`), older ones with `result.response` and `result.tool_calls`; both
are read. The account id is treated like a secret: it is registered for redaction and never put in
an error message.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import httpx

from reco.llm import redact
from reco.llm.providers.base import (
    HttpProvider,
    error_detail,
    error_for_status,
    first_value,
    openai_messages,
    openai_tools,
    parse_arguments,
    parse_openai_message,
    text_of,
)
from reco.llm.settings import ProviderSpec
from reco.llm.types import (
    BadRequestError,
    ChatRequest,
    ChatResponse,
    InvalidResponseError,
    LlmError,
    RateLimitError,
    ToolCall,
    Usage,
)

# Workers AI internal error codes (developers.cloudflare.com/workers-ai/platform/errors/)
_QUOTA_CODES = {3036, 3040}  # daily free allocation used; out of capacity


class CloudflareProvider(HttpProvider):
    def __init__(
        self, spec: ProviderSpec, secrets: Mapping[str, str], transport: httpx.BaseTransport | None = None
    ) -> None:
        super().__init__(spec, secrets, transport)
        self._account = first_value(secrets, spec.account_env)
        redact.register_secret(self._account)

    @property
    def configured(self) -> bool:
        return self._key is not None and self._account is not None

    @property
    def missing(self) -> list[str]:
        out = []
        if self._key is None:
            out.append(" or ".join(self.spec.key_env))
        if self._account is None:
            out.append(" or ".join(self.spec.account_env))
        return out

    def url(self, model: str) -> str:
        return f"{self.spec.base_url}/accounts/{self._account}/ai/run/{model}"

    def headers(self) -> dict[str, str]:
        return {"authorization": f"Bearer {self._key}", "content-type": "application/json"}

    def body(self, request: ChatRequest) -> dict[str, Any]:
        body: dict[str, Any] = {
            "messages": openai_messages(request, self.id),
            self.spec.max_tokens_param: self.max_tokens(request),
        }
        if self.spec.send_temperature and request.temperature is not None:
            body["temperature"] = request.temperature
        if request.tools:
            body["tools"] = openai_tools(request)
        elif request.json_mode and self.spec.json_mode:
            body["response_format"] = {"type": "json_object"}
        body.update(self.spec.extra_body)
        return body

    def _chat(self, request: ChatRequest) -> ChatResponse:
        model = request.model or self.model
        status, data = self.post_json(
            self.url(model), self.headers(), self.body(request), self.timeout(request)
        )
        if data.get("success") is False:
            raise self.error_for(status if status >= 400 else 502, data)
        result = data.get("result")
        if not isinstance(result, dict):
            raise InvalidResponseError(self.id, "the response has no result", status)
        usage_raw = result.get("usage") if isinstance(result.get("usage"), dict) else {}
        usage = Usage(int(usage_raw.get("prompt_tokens") or 0), int(usage_raw.get("completion_tokens") or 0))
        choices = result.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            text, calls, finish = parse_openai_message(self.id, choices[0])
        else:
            if "response" not in result and not result.get("tool_calls"):
                raise InvalidResponseError(self.id, "the result has neither choices nor a response", status)
            text = text_of(result.get("response"))
            calls = tuple(
                ToolCall(
                    id=str(c.get("id") or f"call_{i}"),
                    name=str(c.get("name") or (c.get("function") or {}).get("name") or ""),
                    arguments=parse_arguments(
                        self.id, c.get("arguments", (c.get("function") or {}).get("arguments"))
                    ),
                )
                for i, c in enumerate(result.get("tool_calls") or [])
                if isinstance(c, dict)
            )
            if any(not c.name for c in calls):
                raise InvalidResponseError(self.id, "a tool call has no name", status)
            finish = "tool_calls" if calls else "stop"
        return ChatResponse(text, self.id, model, calls, usage, finish, status=status)

    def error_for(self, status: int, body: Any, headers: Mapping[str, str] | None = None) -> LlmError:
        errors = body.get("errors") if isinstance(body, dict) else None
        code = (
            errors[0].get("code")
            if isinstance(errors, list) and errors and isinstance(errors[0], dict)
            else None
        )
        detail = redact.scrub(error_detail(body))
        if code in _QUOTA_CODES:
            return RateLimitError(self.id, detail, status)
        if status == 410:  # 5028: the model was retired
            return BadRequestError(self.id, detail, status)
        return error_for_status(self.id, status, error_detail(body), headers)
