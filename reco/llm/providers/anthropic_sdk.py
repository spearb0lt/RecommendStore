"""Anthropic (Claude) through the official `anthropic` SDK.

The SDK is imported when the provider is first used, so a deployment without an Anthropic key pays
nothing for it. The key comes from the project's keys file only; SDK login profiles and environment
discovery are not used, so "no key" always means "not configured".

Request rules that come from the current models (see docs/llm.md for sources):

- sampling parameters are not sent and thinking is left on (both are rejected otherwise);
- depth is set with `output_config.effort`;
- a tool call is run only when `stop_reason` is `tool_use`;
- the assistant turn is sent back exactly as received, thinking blocks included;
- a declined request can be re-run server-side on a fallback model (`refusal_fallbacks`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from reco.llm import redact
from reco.llm.providers.base import Provider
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
    ProviderUnavailableError,
    QuotaError,
    RateLimitError,
    ToolCall,
    Usage,
)

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicProvider(Provider):
    def __init__(self, spec: ProviderSpec, secrets: Mapping[str, str], http_client: Any = None) -> None:
        super().__init__(spec, secrets)
        self._http_client = http_client  # tests pass an SDK client built on a mock transport
        self._client: Any = None

    def client(self) -> Any:
        if self._client is None:
            import anthropic

            kwargs: dict[str, Any] = {
                "api_key": self._key,
                "timeout": self.spec.timeout_s,
                "max_retries": self.spec.max_retries,
            }
            if self._http_client is not None:
                kwargs["http_client"] = self._http_client
            elif self.spec.force_ipv4:
                import httpx2  # the SDK's HTTP library; an httpx transport would be rejected

                kwargs["http_client"] = anthropic.DefaultHttpxClient(
                    transport=httpx2.HTTPTransport(local_address="0.0.0.0")
                )
            self._client = anthropic.Anthropic(**kwargs)
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()

    # ------------------------------------------------------------------ request

    def messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "tool":
                block = {"type": "tool_result", "tool_use_id": m.tool_call_id or "", "content": m.content}
                # all results of one step go back in a single user message
                last = out[-1] if out else None
                if (
                    last
                    and last["role"] == "user"
                    and isinstance(last["content"], list)
                    and last["content"]
                    and isinstance(last["content"][0], dict)
                    and last["content"][0].get("type") == "tool_result"
                ):
                    last["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
            elif m.role == "assistant":
                raw = self.own_raw(m)
                if raw:
                    out.append({"role": "assistant", "content": raw})
                    continue
                blocks: list[dict[str, Any]] = [{"type": "text", "text": m.content}] if m.content else []
                blocks += [
                    {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                    for c in m.tool_calls
                ]
                out.append({"role": "assistant", "content": blocks or m.content or "(no reply)"})
            else:
                out.append({"role": "user", "content": m.content})
        return out

    def params(self, request: ChatRequest) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": request.model or self.model,
            "max_tokens": self.max_tokens(request),
            "messages": self.messages(request.messages),
        }
        if request.system:
            params["system"] = request.system
        output_config: dict[str, Any] = {}
        if self.spec.options.get("effort"):
            output_config["effort"] = self.spec.options["effort"]
        if request.json_schema and not request.tools:
            output_config["format"] = {"type": "json_schema", "schema": request.json_schema}
        if output_config:
            params["output_config"] = output_config
        if request.tools:
            params["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in request.tools
            ]
        return params

    # ------------------------------------------------------------------ the call

    def _chat(self, request: ChatRequest) -> ChatResponse:
        import anthropic

        params = self.params(request)
        client = self.client().with_options(timeout=self.timeout(request))
        fallbacks = self.spec.options.get("refusal_fallbacks")
        use_fallbacks = bool(fallbacks) and "haiku" not in str(params["model"])
        # The typed error is raised after the `except` block has ended: the SDK's exception holds the
        # request (and so the key header) and must be neither the cause nor the context of ours.
        failure: LlmError
        try:
            if use_fallbacks:
                response = client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks=fallbacks, **params)
            else:
                response = client.messages.create(**params)
            return self.parse(response, request)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
            failure = AuthError(self.id, "", exc.status_code)
        except anthropic.RateLimitError as exc:
            failure = RateLimitError(self.id, redact.scrub(exc.type), exc.status_code)
        except anthropic.APIStatusError as exc:
            detail = redact.scrub(exc.message)
            if exc.status_code == 402:
                failure = QuotaError(self.id, detail, exc.status_code)
            elif exc.status_code in (408, 504):
                failure = LlmTimeoutError(self.id, detail, exc.status_code)
            elif exc.status_code >= 500:
                failure = ProviderUnavailableError(self.id, detail, exc.status_code)
            else:
                failure = BadRequestError(self.id, detail, exc.status_code)
        except anthropic.APITimeoutError:
            failure = LlmTimeoutError(self.id, f"no response within {self.timeout(request):g} s")
        except anthropic.APIConnectionError as exc:
            failure = ProviderUnavailableError(self.id, f"network error ({type(exc).__name__})")
        raise failure

    def parse(self, response: Any, request: ChatRequest) -> ChatResponse:
        stop = response.stop_reason
        if stop == "schema_enforcement_failed":
            # the output never matched the schema: discard it and run none of its tool calls
            raise InvalidResponseError(self.id, "the output did not match the requested schema", 200)
        texts = [b.text for b in response.content if b.type == "text"]
        calls: tuple[ToolCall, ...] = ()
        if stop == "tool_use":
            calls = tuple(
                ToolCall(b.id, b.name, dict(b.input) if isinstance(b.input, dict) else {})
                for b in response.content
                if b.type == "tool_use"
            )
        usage = response.usage
        tokens_in = (
            int(usage.input_tokens or 0)
            + int(getattr(usage, "cache_read_input_tokens", 0) or 0)
            + int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        )
        finish = {
            "end_turn": "stop",
            "stop_sequence": "stop",
            "max_tokens": "length",
            "refusal": "refusal",
        }.get(stop, "other")
        return ChatResponse(
            # with a schema the JSON is the last text block; otherwise the blocks read as one answer
            text=(texts[-1] if request.json_schema and texts else "".join(texts))
            if finish != "refusal"
            else "",
            provider=self.id,
            model=str(response.model),
            tool_calls=calls,
            usage=Usage(tokens_in, int(usage.output_tokens or 0)),
            finish_reason="tool_calls" if calls else finish,
            status=200,
            raw=list(response.content) if calls else None,
        )
