"""Providers that speak the OpenAI chat-completions format.

Groq, OpenRouter, OpenAI, Mistral, DeepSeek, Together, Cerebras, SambaNova, xAI, Fireworks and the
Hugging Face router share this adapter. What differs between them (base URL, the name of the
token-limit field, whether temperature is accepted, extra body fields) is data in configs/llm.yaml.
"""

from __future__ import annotations

from typing import Any

from reco.llm.providers.base import (
    HttpProvider,
    error_detail,
    error_for_status,
    openai_messages,
    openai_tools,
    parse_openai_message,
)
from reco.llm.types import ChatRequest, ChatResponse, InvalidResponseError, Usage


class OpenAICompatProvider(HttpProvider):
    @property
    def url(self) -> str:
        return f"{self.spec.base_url}/chat/completions"

    def headers(self) -> dict[str, str]:
        return {"authorization": f"Bearer {self._key}", "content-type": "application/json"}

    def body(self, request: ChatRequest) -> dict[str, Any]:
        spec = self.spec
        body: dict[str, Any] = {
            "model": request.model or self.model,
            "messages": openai_messages(request, self.id, ("reasoning_content",)),
            spec.max_tokens_param: self.max_tokens(request),
        }
        if spec.send_temperature and request.temperature is not None:
            body["temperature"] = request.temperature
        if request.tools:
            # JSON mode is never combined with tools: at least one provider rejects the pair
            body["tools"] = openai_tools(request)
            body["tool_choice"] = "auto"
        elif request.json_mode and spec.json_mode:
            body["response_format"] = {"type": "json_object"}
        body.update(spec.extra_body)
        return body

    def _chat(self, request: ChatRequest) -> ChatResponse:
        status, data = self.post_json(self.url, self.headers(), self.body(request), self.timeout(request))
        return self.parse(status, data, request)

    def parse(self, status: int, data: dict[str, Any], request: ChatRequest) -> ChatResponse:
        # a gateway can answer 200 and still report an upstream failure in the body
        if data.get("error") and not data.get("choices"):
            err = data["error"]
            code = err.get("code") if isinstance(err, dict) else None
            raise error_for_status(self.id, code if isinstance(code, int) else 502, error_detail(data))
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise InvalidResponseError(self.id, "the response has no choices", status)
        text, calls, finish = parse_openai_message(self.id, choices[0])
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        message = choices[0].get("message") or {}
        return ChatResponse(
            text=text,
            provider=self.id,
            model=str(data.get("model") or request.model or self.model),
            tool_calls=calls,
            usage=Usage(int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)),
            finish_reason=finish,
            status=status,
            raw={k: message[k] for k in ("reasoning_content",) if message.get(k) is not None} or None,
        )
