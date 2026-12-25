"""Google Gemini through the native `generateContent` endpoint.

The key travels in the `x-goog-api-key` header, never in the query string, so it cannot end up in a
logged URL. Assistant turns are sent back exactly as the model produced them: Gemini 3 and later
attach a thought signature to function-call parts and reject a tool loop that drops it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from reco.llm.providers.base import HttpProvider, error_detail, error_for_status
from reco.llm.types import (
    AuthError,
    ChatRequest,
    ChatResponse,
    InvalidResponseError,
    LlmError,
    Message,
    ToolCall,
    Usage,
)

# JSON Schema keywords the function-declaration schema accepts; anything else is dropped
_SCHEMA_KEYS = {
    "type", "description", "properties", "required", "items", "enum", "minimum", "maximum",
    "minItems", "maxItems", "format", "nullable",
}  # fmt: skip


def _schema(node: Any, inside_properties: bool = False) -> Any:
    if isinstance(node, list):
        return [_schema(n) for n in node]
    if not isinstance(node, dict):
        return node
    if inside_properties:  # a map of property name -> schema: keep every name
        return {name: _schema(sub) for name, sub in node.items()}
    return {
        k: _schema(v, inside_properties=(k == "properties")) for k, v in node.items() if k in _SCHEMA_KEYS
    }


class GeminiProvider(HttpProvider):
    def url(self, model: str) -> str:
        return f"{self.spec.base_url}/models/{model}:generateContent"

    def headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self._key or "", "content-type": "application/json"}

    # ------------------------------------------------------------------ request

    def contents(self, messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "tool":
                part: dict[str, Any] = {
                    "functionResponse": {"name": m.name or "tool", "response": {"result": m.content}}
                }
                if m.tool_call_id and not m.tool_call_id.startswith("local_"):
                    part["functionResponse"]["id"] = m.tool_call_id
                # every result of one step goes back in a single user turn
                if out and out[-1]["role"] == "user" and "functionResponse" in out[-1]["parts"][0]:
                    out[-1]["parts"].append(part)
                else:
                    out.append({"role": "user", "parts": [part]})
            elif m.role == "assistant":
                raw = self.own_raw(m)
                if isinstance(raw, list) and raw:
                    parts = raw
                else:
                    parts = [{"text": m.content}] if m.content else []
                    parts += [{"functionCall": {"name": c.name, "args": c.arguments}} for c in m.tool_calls]
                out.append({"role": "model", "parts": parts or [{"text": ""}]})
            else:
                out.append({"role": "user", "parts": [{"text": m.content}]})
        return out

    def body(self, request: ChatRequest) -> dict[str, Any]:
        generation: dict[str, Any] = {"maxOutputTokens": self.max_tokens(request)}
        if self.spec.send_temperature and request.temperature is not None:
            generation["temperature"] = request.temperature
        level = self.spec.options.get("thinking_level")
        if level:
            generation["thinkingConfig"] = {"thinkingLevel": level}
        body: dict[str, Any] = {"contents": self.contents(request.messages), "generationConfig": generation}
        if request.system:
            body["systemInstruction"] = {"parts": [{"text": request.system}]}
        if request.tools:
            body["tools"] = [
                {
                    "functionDeclarations": [
                        {"name": t.name, "description": t.description, "parameters": _schema(t.parameters)}
                        for t in request.tools
                    ]
                }
            ]
        elif request.json_mode and self.spec.json_mode:
            generation["responseMimeType"] = "application/json"
        return body

    # ------------------------------------------------------------------ response

    def _chat(self, request: ChatRequest) -> ChatResponse:
        model = request.model or self.model
        status, data = self.post_json(
            self.url(model), self.headers(), self.body(request), self.timeout(request)
        )
        candidates = data.get("candidates")
        usage_raw = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
        usage = Usage(
            int(usage_raw.get("promptTokenCount") or 0),
            int(usage_raw.get("candidatesTokenCount") or 0) + int(usage_raw.get("thoughtsTokenCount") or 0),
        )
        if not isinstance(candidates, list) or not candidates:
            if isinstance(data.get("promptFeedback"), dict) and data["promptFeedback"].get("blockReason"):
                return ChatResponse(
                    "", self.id, model, usage=usage, finish_reason="refusal", status=status
                )  # the prompt was blocked: a refusal, not a transport failure
            raise InvalidResponseError(self.id, "the response has no candidates", status)
        cand = candidates[0] if isinstance(candidates[0], dict) else {}
        parts = (cand.get("content") or {}).get("parts") or []
        texts: list[str] = []
        calls: list[ToolCall] = []
        for i, part in enumerate(parts):
            if not isinstance(part, dict) or part.get("thought"):
                continue
            if isinstance(part.get("text"), str):
                texts.append(part["text"])
            fc = part.get("functionCall")
            if isinstance(fc, dict) and fc.get("name"):
                args = fc.get("args") if isinstance(fc.get("args"), dict) else {}
                calls.append(ToolCall(str(fc.get("id") or f"local_{i}"), str(fc["name"]), args))
        reason = str(cand.get("finishReason") or "STOP")
        if calls:
            finish = "tool_calls"
        elif reason == "STOP":
            finish = "stop"
        elif reason == "MAX_TOKENS":
            finish = "length"
        elif reason in ("SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"):
            finish = "refusal"
        else:
            finish = "other"
        return ChatResponse(
            text="".join(texts),
            provider=self.id,
            model=str(data.get("modelVersion") or model),
            tool_calls=tuple(calls),
            usage=usage,
            finish_reason=finish,
            status=status,
            raw=parts if calls else None,
        )

    def error_for(self, status: int, body: Any, headers: Mapping[str, str] | None = None) -> LlmError:
        # an invalid key is a 400 here; the stable signal is the error reason, not the message
        err = body.get("error") if isinstance(body, dict) else None
        if isinstance(err, dict):
            reasons = {d.get("reason") for d in err.get("details") or [] if isinstance(d, dict)}
            if reasons & {"API_KEY_INVALID", "API_KEY_SERVICE_BLOCKED"} or err.get("status") in (
                "UNAUTHENTICATED",
                "PERMISSION_DENIED",
            ):
                return AuthError(self.id, "", status)
        return error_for_status(self.id, status, error_detail(body), headers)
