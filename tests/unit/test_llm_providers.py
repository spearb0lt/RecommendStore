"""Every provider adapter against a mocked HTTP transport: request shape, where the key travels,
error mapping, tool calls, and the "not configured" behaviour of all fifteen. Nothing here touches
the network; the keys are made-up strings."""

from __future__ import annotations

import json
from dataclasses import replace

import httpx
import pytest

from reco.llm.providers import build_provider
from reco.llm.registry import ProviderRegistry
from reco.llm.settings import PROVIDER_IDS, load_config, parse_config
from reco.llm.types import (
    AuthError,
    BadRequestError,
    ChatRequest,
    InvalidResponseError,
    LlmTimeoutError,
    Message,
    NotConfiguredError,
    ProviderUnavailableError,
    QuotaError,
    RateLimitError,
    ToolCall,
    ToolSpec,
)

CFG = load_config()
KEY = "test-key-Zq7Lw2Xv9Tn4Rb6Ym1Kc8Hd3"  # made up; shaped like a token so leaks are easy to spot
ACCOUNT = "acct0123456789abcdef0123456789ab"
OPENAI_COMPAT = [p for p in PROVIDER_IDS if CFG.providers[p].adapter == "openai_compat"]

SEARCH = ToolSpec(
    "search_products",
    "Search the catalog.",
    {
        "type": "object",
        "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1}},
        "required": ["query"],
        "additionalProperties": False,
    },
)


class Wire:
    """A mock transport that records requests and answers from a queue (the last answer repeats)."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.answers[min(len(self.requests), len(self.answers)) - 1]
        if isinstance(answer, Exception):
            raise answer
        status, body = answer
        if isinstance(body, str | bytes):
            return httpx.Response(status, content=body)
        return httpx.Response(status, json=body)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def body(self, i: int = -1) -> dict:
        return json.loads(self.requests[i].content)

    def headers(self, i: int = -1) -> httpx.Headers:
        return self.requests[i].headers


def spec_of(pid: str, **changes):
    return replace(CFG.providers[pid], force_ipv4=False, **changes)


def secrets_for(pid: str) -> dict[str, str]:
    spec = CFG.providers[pid]
    out = {}
    if spec.key_env:
        out[spec.key_env[0]] = KEY
    if spec.account_env:
        out[spec.account_env[0]] = ACCOUNT
    if spec.base_url_env:
        out[spec.base_url_env[0]] = "http://ollama.test:11434"
    return out


def make(pid: str, wire: Wire, **changes):
    return build_provider(spec_of(pid, **changes), secrets_for(pid), wire.transport)


def openai_ok(text: str = "hello", **message):
    return 200, {
        "model": "served-model",
        "choices": [{"message": {"role": "assistant", "content": text, **message}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3},
    }


def ask(**kwargs) -> ChatRequest:
    kwargs.setdefault("messages", [Message("user", "hi")])
    kwargs.setdefault("max_tokens", 64)
    kwargs.setdefault("temperature", 0.3)
    return ChatRequest(**kwargs)


def key_only_in(request: httpx.Request, header: str) -> None:
    """The key is in exactly one header and nowhere else in the request."""
    assert KEY in request.headers[header]
    assert KEY not in str(request.url)
    assert KEY not in request.content.decode()
    assert [name for name, value in request.headers.items() if KEY in value] == [header]


# ------------------------------------------------------------------ the config


def test_the_config_defines_all_fifteen_providers():
    assert len(PROVIDER_IDS) == 15 and set(CFG.providers) == set(PROVIDER_IDS)
    assert sorted(CFG.ordered()) == sorted(PROVIDER_IDS)
    for pid, spec in CFG.providers.items():
        assert spec.model, pid
        assert spec.key_env or spec.base_url_env, pid  # something to be configured with
        if spec.adapter in ("openai_compat", "gemini", "cloudflare"):
            assert spec.base_url.startswith("https://"), pid


def test_a_config_that_drops_a_provider_is_rejected():
    doc = {"providers": {"groq": {"model": "m", "base_url": "https://x.test"}}}
    with pytest.raises(ValueError, match="providers missing"):
        parse_config(doc)


def test_llm_provider_setting_moves_a_provider_to_the_front_and_knows_aliases():
    assert CFG.ordered("mistral")[0] == "mistral"
    assert CFG.ordered("Gemini")[0] == "google"
    assert CFG.ordered("claude")[0] == "anthropic"
    assert CFG.ordered("nonsense") == CFG.ordered()


# ------------------------------------------------------------------ OpenAI-compatible providers


@pytest.mark.parametrize("pid", OPENAI_COMPAT)
def test_openai_compatible_request_shape_and_bearer_header(pid):
    wire = Wire(openai_ok("hello there"))
    provider = make(pid, wire)
    spec = provider.spec
    out = provider.chat(ask(system="You are terse.", json_mode=True))

    request = wire.requests[0]
    assert request.method == "POST"
    assert str(request.url) == spec.base_url + "/chat/completions"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    key_only_in(request, "authorization")

    body = wire.body()
    assert body["model"] == spec.model
    assert body["messages"] == [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "hi"},
    ]
    assert body[spec.max_tokens_param] == max(64, spec.max_tokens_floor)
    other = "max_completion_tokens" if spec.max_tokens_param == "max_tokens" else "max_tokens"
    assert other not in body
    assert ("temperature" in body) == spec.send_temperature
    assert (body.get("response_format") == {"type": "json_object"}) == spec.json_mode
    assert "tools" not in body
    for name, value in spec.extra_body.items():
        assert body[name] == value

    assert (out.text, out.provider, out.model, out.status) == ("hello there", pid, "served-model", 200)
    assert (out.usage.input_tokens, out.usage.output_tokens, out.finish_reason) == (12, 3, "stop")
    assert out.latency_ms >= 0


@pytest.mark.parametrize("pid", OPENAI_COMPAT)
def test_openai_compatible_tool_call_round_trip(pid):
    call = {
        "id": "call_abc",
        "type": "function",
        "function": {"name": "search_products", "arguments": '{"query": "lamp", "limit": 3}'},
    }
    wire = Wire(openai_ok("", tool_calls=[call]), openai_ok("Found one."))
    provider = make(pid, wire)
    request = ask(tools=(SEARCH,), json_mode=True)
    first = provider.chat(request)

    body = wire.body(0)
    assert body["tool_choice"] == "auto" and "response_format" not in body  # never JSON mode with tools
    assert body["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "search_products",
                "description": "Search the catalog.",
                "parameters": SEARCH.parameters,
            },
        }
    ]
    assert first.finish_reason == "tool_calls"
    assert first.tool_calls == (ToolCall("call_abc", "search_products", {"query": "lamp", "limit": 3}),)

    request.messages += [
        first.as_message(),
        Message("tool", "RESULT", tool_call_id="call_abc", name="search_products"),
    ]
    assert provider.chat(request).text == "Found one."
    sent = wire.body(1)["messages"]
    assert sent[1]["role"] == "assistant"
    assert sent[1]["tool_calls"][0]["id"] == "call_abc"
    assert json.loads(sent[1]["tool_calls"][0]["function"]["arguments"]) == {"query": "lamp", "limit": 3}
    assert sent[2] == {"role": "tool", "tool_call_id": "call_abc", "content": "RESULT"}


def test_reasoning_is_echoed_only_to_the_provider_that_wrote_it():
    wire = Wire(openai_ok("", reasoning_content="thinking...", tool_calls=[]), openai_ok("done"))
    deepseek = make("deepseek", wire)
    first = deepseek.chat(ask())
    assert first.raw == {"reasoning_content": "thinking..."}
    follow_up = ask(messages=[Message("user", "hi"), first.as_message(), Message("user", "and?")])
    deepseek.chat(follow_up)
    assert wire.body(1)["messages"][1]["reasoning_content"] == "thinking..."

    other = Wire(openai_ok("done"))
    make("groq", other).chat(follow_up)
    assert "reasoning_content" not in other.body()["messages"][1]


ERRORS = [
    (401, {"error": {"message": f"Incorrect API key provided: {KEY}"}}, AuthError),
    (403, {"error": {"message": "forbidden"}}, AuthError),
    (402, {"error": {"message": "Insufficient credits"}}, QuotaError),
    (429, {"error": {"message": "Rate limit reached"}}, RateLimitError),
    (400, {"error": {"message": "max_tokens is not supported"}}, BadRequestError),
    (404, {"error": {"message": "model not found"}}, BadRequestError),
    (422, {"detail": "unprocessable"}, BadRequestError),
    (408, {"error": {"message": "timeout"}}, LlmTimeoutError),
    (504, "<html>gateway timeout</html>", LlmTimeoutError),
    (500, {"error": {"message": "internal"}}, ProviderUnavailableError),
    (503, "upstream connect error", ProviderUnavailableError),
]


@pytest.mark.parametrize(("status", "body", "expected"), ERRORS)
def test_http_statuses_map_to_typed_errors(status, body, expected):
    wire = Wire((status, body))
    with pytest.raises(expected) as caught:
        make("groq", wire).chat(ask())
    exc = caught.value
    assert type(exc) is expected and exc.status == status and exc.provider == "groq"
    assert KEY not in str(exc)
    if expected is AuthError:
        assert exc.detail == ""  # providers echo part of a rejected key; none of their text is kept
    assert len(wire.requests) == 1  # an adapter never retries on its own


def test_rate_limit_carries_retry_after():
    def handler(request):
        return httpx.Response(429, json={"error": {"message": "slow down"}}, headers={"retry-after": "7"})

    provider = build_provider(spec_of("groq"), secrets_for("groq"), httpx.MockTransport(handler))
    with pytest.raises(RateLimitError) as caught:
        provider.chat(ask())
    assert caught.value.retry_after == 7.0


def test_network_failures_and_timeouts_are_typed_and_carry_no_request():
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    for raised, expected in [
        (httpx.ConnectError("boom", request=request), ProviderUnavailableError),
        (httpx.ReadTimeout("slow", request=request), LlmTimeoutError),
    ]:
        with pytest.raises(expected) as caught:
            make("groq", Wire(raised)).chat(ask())
        exc = caught.value
        assert exc.status is None and "api.groq.com" not in str(exc)
        assert exc.__cause__ is None and exc.__context__ is None  # nothing that references the request


def test_unusable_success_bodies_are_invalid_responses():
    for body in ("not json", {"choices": []}, {"choices": [{"finish_reason": "stop"}]}, ["a list"]):
        with pytest.raises(InvalidResponseError):
            make("mistral", Wire((200, body))).chat(ask())
    bad_arguments = {"id": "c1", "function": {"name": "search_products", "arguments": "{not json"}}
    with pytest.raises(InvalidResponseError):
        make("mistral", Wire(openai_ok("", tool_calls=[bad_arguments]))).chat(ask(tools=(SEARCH,)))


def test_a_gateway_error_inside_a_200_is_still_an_error():
    wire = Wire((200, {"error": {"code": 429, "message": "Provider returned error"}}))
    with pytest.raises(RateLimitError):
        make("openrouter", wire).chat(ask())
    wire = Wire((200, {"error": {"message": "upstream failed"}}))
    with pytest.raises(ProviderUnavailableError):
        make("openrouter", wire).chat(ask())


def test_redirects_are_not_followed():
    def handler(request):
        return httpx.Response(302, headers={"location": "https://elsewhere.test/steal"})

    calls = []

    def counting(request):
        calls.append(str(request.url))
        return handler(request)

    provider = build_provider(spec_of("openai"), secrets_for("openai"), httpx.MockTransport(counting))
    with pytest.raises(InvalidResponseError):
        provider.chat(ask())
    assert len(calls) == 1 and "elsewhere" not in calls[0]


def test_finish_reasons_are_normalised():
    for reason, expected in [("length", "length"), ("content_filter", "refusal"), ("weird", "other")]:
        status, body = openai_ok("x")
        body["choices"][0]["finish_reason"] = reason
        assert make("groq", Wire((status, body))).chat(ask()).finish_reason == expected


# ------------------------------------------------------------------ Gemini


def gemini_ok(parts, reason="STOP"):
    return 200, {
        "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": reason}],
        "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 4, "thoughtsTokenCount": 2},
        "modelVersion": "gemini-served",
    }


def test_gemini_request_shape_and_key_header():
    wire = Wire(gemini_ok([{"text": "bonjour"}]))
    provider = make("google", wire)
    spec = provider.spec
    out = provider.chat(ask(system="Be brief.", json_mode=True))

    request = wire.requests[0]
    assert str(request.url) == f"{spec.base_url}/models/{spec.model}:generateContent"
    assert request.url.query == b""  # the key is never a query parameter
    assert request.headers["x-goog-api-key"] == KEY and "authorization" not in request.headers
    key_only_in(request, "x-goog-api-key")

    body = wire.body()
    assert body["systemInstruction"] == {"parts": [{"text": "Be brief."}]}
    assert body["contents"] == [{"role": "user", "parts": [{"text": "hi"}]}]
    generation = body["generationConfig"]
    assert generation["maxOutputTokens"] == max(64, spec.max_tokens_floor)
    assert generation["responseMimeType"] == "application/json"
    assert ("temperature" in generation) == spec.send_temperature
    if spec.options.get("thinking_level"):
        assert generation["thinkingConfig"] == {"thinkingLevel": spec.options["thinking_level"]}
    assert (out.text, out.model, out.finish_reason) == ("bonjour", "gemini-served", "stop")
    assert (out.usage.input_tokens, out.usage.output_tokens) == (9, 6)  # thinking tokens are billed output


def test_gemini_tool_loop_sends_the_model_turn_back_unchanged():
    model_parts = [
        {"text": "planning", "thought": True},
        {"functionCall": {"name": "search_products", "args": {"query": "lamp"}}, "thoughtSignature": "SIG=="},
    ]
    wire = Wire(gemini_ok(model_parts), gemini_ok([{"text": "Here."}]))
    provider = make("google", wire)
    request = ask(tools=(SEARCH,), json_mode=True)
    first = provider.chat(request)

    declared = wire.body(0)["tools"][0]["functionDeclarations"][0]
    assert declared["name"] == "search_products"
    assert "additionalProperties" not in declared["parameters"]  # not part of the accepted schema subset
    assert set(declared["parameters"]["properties"]) == {"query", "limit"}  # property names survive
    assert "responseMimeType" not in wire.body(0)["generationConfig"]
    assert first.text == "" and first.finish_reason == "tool_calls"  # thought parts are not the answer
    (call,) = first.tool_calls
    assert (call.name, call.arguments) == ("search_products", {"query": "lamp"})
    assert call.id.startswith("local_")  # the API gave no id, so one was made up locally

    request.messages += [
        first.as_message(),
        Message("tool", "RESULT", tool_call_id=call.id, name="search_products"),
    ]
    provider.chat(request)
    contents = wire.body(1)["contents"]
    assert contents[1] == {"role": "model", "parts": model_parts}  # thought signature included
    assert contents[2] == {
        "role": "user",
        "parts": [{"functionResponse": {"name": "search_products", "response": {"result": "RESULT"}}}],
    }


def test_gemini_keeps_a_real_call_id_and_groups_results_of_one_step():
    parts = [
        {"functionCall": {"id": "fc_1", "name": "search_products", "args": {"query": "a"}}},
        {"functionCall": {"id": "fc_2", "name": "search_products", "args": {"query": "b"}}},
    ]
    wire = Wire(gemini_ok(parts), gemini_ok([{"text": "ok"}]))
    provider = make("google", wire)
    request = ask(tools=(SEARCH,))
    first = provider.chat(request)
    assert [c.id for c in first.tool_calls] == ["fc_1", "fc_2"]
    request.messages += [first.as_message()] + [
        Message("tool", f"R{i}", tool_call_id=c.id, name=c.name) for i, c in enumerate(first.tool_calls)
    ]
    provider.chat(request)
    results = wire.body(1)["contents"][2]["parts"]
    assert [p["functionResponse"]["id"] for p in results] == ["fc_1", "fc_2"]


def test_gemini_errors():
    invalid_key = {
        "error": {
            "code": 400,
            "message": f"API key not valid: {KEY}",
            "status": "INVALID_ARGUMENT",
            "details": [{"reason": "API_KEY_INVALID"}],
        }
    }
    with pytest.raises(AuthError) as caught:
        make("google", Wire((400, invalid_key))).chat(ask())
    assert KEY not in str(caught.value) and caught.value.detail == ""
    with pytest.raises(BadRequestError):
        make("google", Wire((400, {"error": {"message": "bad field", "status": "INVALID_ARGUMENT"}}))).chat(
            ask()
        )
    with pytest.raises(RateLimitError):
        make("google", Wire((429, {"error": {"status": "RESOURCE_EXHAUSTED"}}))).chat(ask())
    with pytest.raises(ProviderUnavailableError):
        make("google", Wire((503, {"error": {"message": "high demand"}}))).chat(ask())
    with pytest.raises(InvalidResponseError):
        make("google", Wire((200, {"candidates": []}))).chat(ask())
    blocked = make("google", Wire((200, {"promptFeedback": {"blockReason": "SAFETY"}}))).chat(ask())
    assert blocked.finish_reason == "refusal" and blocked.text == ""
    assert (
        make("google", Wire(gemini_ok([{"text": "cut"}], "MAX_TOKENS"))).chat(ask()).finish_reason == "length"
    )


# ------------------------------------------------------------------ Cloudflare Workers AI


def test_cloudflare_request_shape_needs_token_and_account():
    wire = Wire((200, {"success": True, "result": {"choices": openai_ok("salut")[1]["choices"]}}))
    provider = make("cloudflare", wire)
    spec = provider.spec
    out = provider.chat(ask(system="S", json_mode=True))

    request = wire.requests[0]
    assert str(request.url) == f"{spec.base_url}/accounts/{ACCOUNT}/ai/run/{spec.model}"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    key_only_in(request, "authorization")
    body = wire.body()
    assert "model" not in body  # the model is part of the URL
    assert body["messages"][0] == {"role": "system", "content": "S"}
    assert body[spec.max_tokens_param] == max(64, spec.max_tokens_floor)
    assert ("response_format" in body) == spec.json_mode
    assert (out.text, out.provider, out.model) == ("salut", "cloudflare", spec.model)

    for missing, name in [
        ("CLOUDFLARE_API_TOKEN", "CLOUDFLARE_API_TOKEN"),
        ("CLOUDFLARE_ACCOUNT_ID", "ACCOUNT"),
    ]:
        partial = {k: v for k, v in secrets_for("cloudflare").items() if k != missing}
        idle = Wire((200, {}))
        half = build_provider(spec_of("cloudflare"), partial, idle.transport)
        assert not half.configured and any(name in m for m in half.missing)
        with pytest.raises(NotConfiguredError):
            half.chat(ask())
        assert idle.requests == []


def test_cloudflare_reads_both_answer_formats_and_tool_calls():
    legacy = {
        "success": True,
        "result": {
            "response": "",
            "tool_calls": [{"name": "search_products", "arguments": {"query": "mug"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        },
    }
    out = make("cloudflare", Wire((200, legacy))).chat(ask(tools=(SEARCH,)))
    assert out.finish_reason == "tool_calls" and out.usage.total == 7
    assert (out.tool_calls[0].name, out.tool_calls[0].arguments) == ("search_products", {"query": "mug"})

    call = {
        "id": "c9",
        "type": "function",
        "function": {"name": "search_products", "arguments": '{"query":"x"}'},
    }
    modern = {"success": True, "result": {"choices": openai_ok("", tool_calls=[call])[1]["choices"]}}
    wire = Wire((200, modern))
    out = make("cloudflare", wire).chat(ask(tools=(SEARCH,), json_mode=True))
    assert out.tool_calls == (ToolCall("c9", "search_products", {"query": "x"}),)
    assert wire.body()["tools"][0]["function"]["name"] == "search_products"
    assert "response_format" not in wire.body()

    assert make("cloudflare", Wire((200, {"success": True, "result": {"response": "plain"}}))).chat(
        ask()
    ).text == ("plain")


def test_cloudflare_errors_never_show_the_account_id():
    cases = [
        (401, {"success": False, "errors": [{"code": 10000, "message": "Authentication error"}]}, AuthError),
        (429, {"success": False, "errors": [{"code": 3040, "message": "out of capacity"}]}, RateLimitError),
        (
            400,
            {"success": False, "errors": [{"code": 3036, "message": "daily allocation used"}]},
            RateLimitError,
        ),
        (410, {"success": False, "errors": [{"code": 5028, "message": "model retired"}]}, BadRequestError),
        (
            404,
            {"success": False, "errors": [{"code": 7003, "message": f"no route for /accounts/{ACCOUNT}/ai"}]},
            BadRequestError,
        ),
        (200, {"success": False, "errors": [{"code": 1, "message": "failed"}]}, ProviderUnavailableError),
        (200, {"success": True, "result": {}}, InvalidResponseError),
    ]
    for status, body, expected in cases:
        with pytest.raises(expected) as caught:
            make("cloudflare", Wire((status, body))).chat(ask())
        assert ACCOUNT not in str(caught.value) and KEY not in str(caught.value)


# ------------------------------------------------------------------ Ollama


def ollama_ok(content="hej", **message):
    return 200, {
        "model": "qwen3:4b",
        "message": {"role": "assistant", "content": content, **message},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 8,
        "eval_count": 5,
    }


def test_ollama_needs_only_a_base_url_and_sends_no_key_unless_one_is_set():
    wire = Wire(ollama_ok())
    spec = spec_of("ollama")
    local = build_provider(spec, {"OLLAMA_BASE_URL": "http://ollama.test:11434/"}, wire.transport)
    assert local.configured
    out = local.chat(ask(system="S", json_mode=True))

    request = wire.requests[0]
    assert str(request.url) == "http://ollama.test:11434/api/chat"
    assert "authorization" not in request.headers
    body = wire.body()
    assert body["model"] == spec.model and body["stream"] is False
    assert body["messages"] == [{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}]
    assert body["options"]["num_predict"] == 64 and body["options"]["temperature"] == 0.3
    assert body["format"] == "json"
    if "think" in spec.options:
        assert body["think"] is spec.options["think"]
    assert (out.text, out.usage.input_tokens, out.usage.output_tokens) == ("hej", 8, 5)

    hosted_wire = Wire(ollama_ok())
    hosted = build_provider(
        spec, {"OLLAMA_BASE_URL": "https://ollama.test", "OLLAMA_API_KEY": KEY}, hosted_wire.transport
    )
    hosted.chat(ask())
    assert hosted_wire.headers()["authorization"] == f"Bearer {KEY}"
    key_only_in(hosted_wire.requests[0], "authorization")


def test_ollama_tool_calls_use_objects_and_tool_names():
    call = {"function": {"name": "search_products", "arguments": {"query": "tea"}}}
    wire = Wire(ollama_ok("", tool_calls=[call]), ollama_ok("Tea it is."))
    provider = make("ollama", wire)
    request = ask(tools=(SEARCH,))
    first = provider.chat(request)
    assert first.finish_reason == "tool_calls" and first.tool_calls[0].arguments == {"query": "tea"}
    assert wire.body(0)["tools"][0]["function"]["parameters"] == SEARCH.parameters
    assert "format" not in wire.body(0)

    request.messages += [
        first.as_message(),
        Message("tool", "RESULT", tool_call_id="call_0", name="search_products"),
    ]
    provider.chat(request)
    sent = wire.body(1)["messages"]
    assert sent[1]["tool_calls"] == [
        {"type": "function", "function": {"name": "search_products", "arguments": {"query": "tea"}}}
    ]
    assert sent[2] == {"role": "tool", "tool_name": "search_products", "content": "RESULT"}


def test_ollama_errors_and_installed_models():
    with pytest.raises(BadRequestError):
        make("ollama", Wire((404, {"error": "model 'qwen3:4b' not found"}))).chat(ask())
    with pytest.raises(ProviderUnavailableError):
        make("ollama", Wire((200, {"error": "something broke"}))).chat(ask())
    with pytest.raises(ProviderUnavailableError):
        make("ollama", Wire(httpx.ConnectError("refused"))).chat(ask())
    with pytest.raises(InvalidResponseError):
        make("ollama", Wire((200, {"done": True}))).chat(ask())
    wire = Wire((200, {"models": [{"name": "qwen3:4b"}, {"name": "gemma4:4b"}, {"size": 1}]}))
    assert make("ollama", wire).installed_models() == ["qwen3:4b", "gemma4:4b"]
    assert wire.requests[0].method == "GET" and wire.requests[0].url.path == "/api/tags"


# ------------------------------------------------------------------ Anthropic (official SDK)


class SdkWire:
    """The same idea for the Anthropic SDK, which runs on its own HTTP library."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []

    def client(self):
        import anthropic
        import httpx2

        def handler(request):
            self.requests.append(request)
            status, body = self.answers[min(len(self.requests), len(self.answers)) - 1]
            return httpx2.Response(status, json=body)

        return anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler))

    def body(self, i: int = -1) -> dict:
        return json.loads(self.requests[i].content)


def claude_ok(content, stop="end_turn", model="claude-opus-5-6"):
    return 200, {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {"input_tokens": 11, "output_tokens": 7, "cache_read_input_tokens": 3},
    }


def claude(wire: SdkWire, **changes):
    spec = spec_of("anthropic", max_retries=0, **changes)
    return build_provider(spec, {"ANTHROPIC_API_KEY": KEY}, wire.client())


def test_anthropic_request_follows_the_current_model_rules():
    wire = SdkWire(claude_ok([{"type": "text", "text": "Bonjour."}]))
    provider = claude(wire)
    spec = provider.spec
    out = provider.chat(ask(system="Be brief."))

    request = wire.requests[0]
    assert request.method == "POST" and request.url.host == "api.anthropic.com"
    assert request.url.path == "/v1/messages"
    # the SDK chooses the credential header; the key must be in exactly one and nowhere else
    holders = [name for name, value in request.headers.items() if KEY in value]
    assert len(holders) == 1 and holders[0] in ("x-api-key", "authorization")
    assert KEY not in str(request.url) and KEY not in request.content.decode()

    body = wire.body()
    assert body["model"] == spec.model == "claude-opus-5-6"
    assert body["system"] == "Be brief."  # the system prompt is a top-level field, not a message
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert body["max_tokens"] == max(64, spec.max_tokens_floor)
    # sampling parameters and a thinking override are rejected by current models: neither is sent
    assert not {"temperature", "top_p", "top_k", "thinking", "tool_choice"} & set(body)
    assert body["output_config"] == {"effort": spec.options["effort"]}
    # a declined request is re-run server-side on a fallback model
    assert body["fallbacks"] == spec.options["refusal_fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in request.headers["anthropic-beta"]

    assert (out.text, out.model, out.finish_reason, out.status) == (
        "Bonjour.",
        "claude-opus-5-6",
        "stop",
        200,
    )
    assert (out.usage.input_tokens, out.usage.output_tokens) == (14, 7)  # cached input counts as input


def test_anthropic_tool_loop_returns_the_assistant_turn_unchanged():
    turn = [
        {"type": "thinking", "thinking": "", "signature": "SIGNATURE"},
        {"type": "tool_use", "id": "toolu_1", "name": "search_products", "input": {"query": "lamp"}},
        {"type": "tool_use", "id": "toolu_2", "name": "search_products", "input": {"query": "desk"}},
    ]
    wire = SdkWire(claude_ok(turn, "tool_use"), claude_ok([{"type": "text", "text": "Two found."}]))
    provider = claude(wire)
    request = ask(tools=(SEARCH,))
    first = provider.chat(request)
    assert wire.body(0)["tools"] == [
        {"name": "search_products", "description": "Search the catalog.", "input_schema": SEARCH.parameters}
    ]
    assert first.finish_reason == "tool_calls"
    assert first.tool_calls == (
        ToolCall("toolu_1", "search_products", {"query": "lamp"}),
        ToolCall("toolu_2", "search_products", {"query": "desk"}),
    )

    request.messages += [first.as_message()] + [
        Message("tool", f"R{i}", tool_call_id=c.id, name=c.name) for i, c in enumerate(first.tool_calls)
    ]
    assert provider.chat(request).text == "Two found."
    sent = wire.body(1)["messages"]
    echoed = sent[1]["content"]
    assert sent[1]["role"] == "assistant" and [b["type"] for b in echoed] == [
        "thinking",
        "tool_use",
        "tool_use",
    ]
    assert echoed[0]["signature"] == "SIGNATURE"  # thinking blocks go back as they came
    assert sent[2] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": "R0"},
            {"type": "tool_result", "tool_use_id": "toolu_2", "content": "R1"},
        ],
    }


def test_anthropic_runs_tools_only_on_tool_use_and_discards_schema_failures():
    block = {"type": "tool_use", "id": "toolu_1", "name": "search_products", "input": {"query": "x"}}
    cut = claude(SdkWire(claude_ok([block], "max_tokens"))).chat(ask(tools=(SEARCH,)))
    assert cut.tool_calls == () and cut.finish_reason == "length"  # a truncated call is not run

    with pytest.raises(InvalidResponseError):
        claude(SdkWire(claude_ok([block], "schema_enforcement_failed"))).chat(ask(tools=(SEARCH,)))

    refused = claude(SdkWire(claude_ok([{"type": "text", "text": "partial"}], "refusal"))).chat(ask())
    assert refused.finish_reason == "refusal" and refused.text == ""


def test_anthropic_haiku_gets_no_server_side_fallback_and_a_schema_becomes_output_config():
    wire = SdkWire(claude_ok([{"type": "text", "text": '{"a": 1}'}], model="claude-haiku-5-5"))
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
    out = claude(wire, model="claude-haiku-5-5").chat(ask(json_mode=True, json_schema=schema))
    body = wire.body()
    assert "fallbacks" not in body and "anthropic-beta" not in wire.requests[0].headers
    assert body["output_config"]["format"] == {"type": "json_schema", "schema": schema}
    assert out.text == '{"a": 1}'


@pytest.mark.parametrize(
    ("status", "kind", "expected"),
    [
        (401, "authentication_error", AuthError),
        (403, "permission_error", AuthError),
        (429, "rate_limit_error", RateLimitError),
        (400, "invalid_request_error", BadRequestError),
        (404, "not_found_error", BadRequestError),
        (413, "request_too_large", BadRequestError),
        (500, "api_error", ProviderUnavailableError),
        (529, "overloaded_error", ProviderUnavailableError),
        (504, "timeout_error", LlmTimeoutError),
    ],
)
def test_anthropic_errors_are_typed_and_hold_no_key(status, kind, expected):
    body = {"type": "error", "error": {"type": kind, "message": f"problem with key {KEY}"}}
    wire = SdkWire((status, body))
    with pytest.raises(expected) as caught:
        claude(wire).chat(ask())
    exc = caught.value
    assert type(exc) is expected and exc.status == status
    assert KEY not in str(exc) and KEY not in repr(exc.args)
    assert exc.__cause__ is None and exc.__context__ is None  # the SDK error holds the request
    assert len(wire.requests) == 1


# ------------------------------------------------------------------ not configured: all fifteen


@pytest.mark.parametrize("pid", PROVIDER_IDS)
def test_every_provider_without_a_key_reports_not_configured_and_sends_nothing(pid):
    wire = Wire((500, {}))
    spec = spec_of(pid)
    transport = None if spec.adapter == "anthropic" else wire.transport
    provider = build_provider(spec, {}, transport)  # building never needs a key and never fails
    assert provider.configured is False
    assert provider.missing and all(name.isupper() or " or " in name for name in provider.missing)
    with pytest.raises(NotConfiguredError) as caught:
        provider.chat(ask())
    assert caught.value.provider == pid and "not configured" in str(caught.value)
    assert wire.requests == []
    if spec.adapter == "anthropic":
        assert provider._client is None  # the SDK client was never built
    # blank values count as missing too
    blank = dict.fromkeys((*spec.key_env, *spec.account_env, *spec.base_url_env), "  ")
    assert build_provider(spec, blank, transport).configured is False


def test_the_registry_lists_all_fifteen_whatever_is_configured():
    empty = ProviderRegistry(CFG, secrets={})
    status = empty.status()
    assert [row["id"] for row in status] == CFG.ordered() and len(status) == 15
    assert not any(row["configured"] for row in status)
    assert all(row["default_model"] and row["health"] is None for row in status)
    assert empty.configured() == []
    health = empty.check("openai")
    assert (health.ok, health.error, health.status) == (False, "NotConfiguredError", None)

    wire = Wire(openai_ok("ok"))
    some = ProviderRegistry(
        CFG, secrets={"MISTRAL_API_KEY": KEY, "LLM_PROVIDER": "mistral"}, transports={"*": wire.transport}
    )
    assert some.configured() == ["mistral"] and some.order[0] == "mistral"
    health = some.check("mistral")
    assert (health.ok, health.status, health.error, health.model) == (True, 200, None, "served-model")
    assert json.loads(wire.requests[0].content)["messages"][-1]["content"].startswith("Reply with")
    assert KEY not in json.dumps(some.status())
    assert next(row for row in some.status() if row["id"] == "mistral")["health"]["ok"] is True


def test_a_visitor_key_builds_a_one_off_adapter_that_forgets_it():
    from reco.llm import redact

    wire = Wire(openai_ok("ok"))
    registry = ProviderRegistry(CFG, secrets={}, transports={"*": wire.transport})
    visitor_key = "visitor-key-0123456789abcdefghij"
    byok = registry.with_key("together", visitor_key)
    assert byok is not None and byok.configured and not registry.providers["together"].configured
    byok.chat(ask())
    assert wire.headers()["authorization"] == f"Bearer {visitor_key}"
    assert visitor_key in redact._secrets
    byok.forget_key()
    assert visitor_key not in redact._secrets and not byok.configured
    assert registry.with_key("nonsense", visitor_key) is None
    assert registry.with_key("ollama", visitor_key) is not None  # ollama has an optional key
