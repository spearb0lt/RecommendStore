"""Ollama through its native `/api/chat` endpoint.

A local runner needs no key: the provider is configured as soon as a base URL is set. An optional
key is sent as a Bearer token for ollama.com. Differences from the OpenAI format: tool-call
arguments are objects, a tool result names the tool instead of a call id, and usage is reported as
`prompt_eval_count` and `eval_count`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import httpx

from reco.llm.providers.base import HttpProvider, first_value, parse_arguments
from reco.llm.settings import ProviderSpec
from reco.llm.types import ChatRequest, ChatResponse, InvalidResponseError, Message, ToolCall, Usage


class OllamaProvider(HttpProvider):
    def __init__(
        self, spec: ProviderSpec, secrets: Mapping[str, str], transport: httpx.BaseTransport | None = None
    ) -> None:
        super().__init__(spec, secrets, transport)
        self._base = (first_value(secrets, spec.base_url_env) or spec.base_url or "").rstrip("/")

    @property
    def configured(self) -> bool:
        return bool(self._base)

    @property
    def missing(self) -> list[str]:
        return [] if self.configured else [" or ".join(self.spec.base_url_env)]

    def headers(self) -> dict[str, str]:
        headers = {"content-type": "application/json"}
        if self._key:
            headers["authorization"] = f"Bearer {self._key}"
        return headers

    def messages(self, request: ChatRequest) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if request.system:
            out.append({"role": "system", "content": request.system})
        out.extend(self._message(m) for m in request.messages)
        return out

    @staticmethod
    def _message(m: Message) -> dict[str, Any]:
        if m.role == "tool":
            return {"role": "tool", "tool_name": m.name or "", "content": m.content}
        if m.role == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": m.content or ""}
            if m.tool_calls:
                msg["tool_calls"] = [
                    {"type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                    for c in m.tool_calls
                ]
            return msg
        return {"role": "user", "content": m.content}

    def body(self, request: ChatRequest) -> dict[str, Any]:
        options: dict[str, Any] = {"num_predict": self.max_tokens(request)}
        if self.spec.send_temperature and request.temperature is not None:
            options["temperature"] = request.temperature
        body: dict[str, Any] = {
            "model": request.model or self.model,
            "messages": self.messages(request),
            "stream": False,
            "options": options,
        }
        if "think" in self.spec.options:
            body["think"] = self.spec.options["think"]
        if request.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
                }
                for t in request.tools
            ]
        elif request.json_mode and self.spec.json_mode:
            body["format"] = request.json_schema or "json"
        return body

    def _chat(self, request: ChatRequest) -> ChatResponse:
        status, data = self.post_json(
            f"{self._base}/api/chat", self.headers(), self.body(request), self.timeout(request)
        )
        if isinstance(data.get("error"), str):
            raise self.error_for(502, data)
        message = data.get("message")
        if not isinstance(message, dict):
            raise InvalidResponseError(self.id, "the response has no message", status)
        calls = []
        for i, call in enumerate(message.get("tool_calls") or []):
            fn = call.get("function") if isinstance(call, dict) else None
            if not isinstance(fn, dict) or not fn.get("name"):
                raise InvalidResponseError(self.id, "a tool call has no function name", status)
            calls.append(
                ToolCall(f"call_{i}", str(fn["name"]), parse_arguments(self.id, fn.get("arguments")))
            )
        reason = str(data.get("done_reason") or "stop")
        finish = "tool_calls" if calls else ("length" if reason == "length" else "stop")
        return ChatResponse(
            text=str(message.get("content") or ""),
            provider=self.id,
            model=str(data.get("model") or request.model or self.model),
            tool_calls=tuple(calls),
            usage=Usage(int(data.get("prompt_eval_count") or 0), int(data.get("eval_count") or 0)),
            finish_reason=finish,
            status=status,
        )

    def installed_models(self, timeout: float = 5.0) -> list[str]:
        """Model tags present on the server (`GET /api/tags`)."""
        _, data = self.get_json(f"{self._base}/api/tags", self.headers(), timeout)
        models = data.get("models") if isinstance(data, dict) else None
        return [str(m.get("name")) for m in models or [] if isinstance(m, dict) and m.get("name")]
