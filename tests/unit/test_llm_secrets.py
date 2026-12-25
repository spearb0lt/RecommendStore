"""Key material never reaches an exception, a traceback or a log record.

Every adapter is driven into each of its failure paths with a provider that echoes the key back, and
with logging turned all the way up. The keys are made-up strings."""

from __future__ import annotations

import json
import logging
import traceback
from dataclasses import replace

import httpx
import pytest

from reco.llm import redact
from reco.llm.budget import DailyBudget
from reco.llm.providers import build_provider
from reco.llm.registry import ProviderRegistry
from reco.llm.router import LlmRouter
from reco.llm.settings import PROVIDER_IDS, load_config
from reco.llm.types import AllProvidersFailedError, ChatRequest, LlmError, Message

CFG = load_config()
KEY = "leak-check-Pq8Zr3Wn6Vt1Xb4Mc7Jd2Lf9"
ACCOUNT = "acct9f8e7d6c5b4a39281706f5e4d3c2b1"
OLLAMA_URL = "http://ollama.test:11434"


def secrets_for(pid: str) -> dict[str, str]:
    spec = CFG.providers[pid]
    out = {name: KEY for name in spec.key_env[:1]}
    out.update({name: ACCOUNT for name in spec.account_env[:1]})
    out.update({name: OLLAMA_URL for name in spec.base_url_env[:1]})
    return out


def echoing(status: int):
    """A provider that repeats the credentials it was sent in every field an error can have."""

    def body(request) -> dict:
        sent = " ".join(f"{k}: {v}" for k, v in request.headers.items())
        text = f"Invalid credentials. You sent {sent} to {request.url}. Key {KEY[:6]}***{KEY[-4:]} rejected."
        return {
            "error": {"message": text, "type": "invalid_request_error", "code": text, "status": "INVALID"},
            "errors": [{"code": 1, "message": text}],
            "detail": text,
            "message": text,
            "success": False,
            "type": "error",
        }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=body(request))

    return handler, body


def provider_for(pid: str, status: int):
    spec = replace(CFG.providers[pid], force_ipv4=False, max_retries=0)
    handler, body = echoing(status)
    if spec.adapter == "anthropic":
        import anthropic
        import httpx2

        def sdk_handler(request):
            return httpx2.Response(status, json=body(request))

        transport = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(sdk_handler))
    else:
        transport = httpx.MockTransport(handler)
    return build_provider(spec, secrets_for(pid), transport)


def everything_about(exc: BaseException) -> str:
    """All the text an error handler, a logger or a crash reporter could take from an exception."""
    seen, parts, cur = set(), [], exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        parts += [str(cur), repr(cur), repr(cur.args), repr(getattr(cur, "__dict__", {}))]
        parts += traceback.format_exception(cur)
        cur = cur.__cause__ or cur.__context__
    return "\n".join(parts)


def assert_clean(text: str) -> None:
    assert KEY not in text
    assert ACCOUNT not in text
    assert KEY[:12] not in text and KEY[-12:] not in text  # not even part of it
    assert "Bearer " + KEY[:4] not in text


REQUEST = ChatRequest(messages=[Message("user", "hi")], max_tokens=16)


@pytest.mark.parametrize("pid", PROVIDER_IDS)
@pytest.mark.parametrize("status", [400, 401, 403, 404, 429, 500])
def test_no_adapter_lets_a_key_into_an_exception_or_a_log_record(pid, status, caplog):
    caplog.set_level(logging.DEBUG)  # every logger, including the HTTP client libraries
    provider = provider_for(pid, status)
    with pytest.raises(LlmError) as caught:
        provider.chat(ChatRequest(messages=[Message("user", "hi")], max_tokens=16))
    exc = caught.value
    assert exc.status == status and exc.provider == pid
    assert_clean(everything_about(exc))
    assert exc.__cause__ is None and exc.__context__ is None
    for record in caplog.records:
        assert_clean(record.getMessage())
        assert_clean(repr(record.args))
    assert_clean(caplog.text)


@pytest.mark.parametrize("pid", [p for p in PROVIDER_IDS if p != "anthropic"])
def test_a_transport_failure_does_not_expose_the_request(pid, caplog):
    caplog.set_level(logging.DEBUG)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot reach {request.url} with {dict(request.headers)}", request=request)

    spec = replace(CFG.providers[pid], force_ipv4=False)
    provider = build_provider(spec, secrets_for(pid), httpx.MockTransport(handler))
    with pytest.raises(LlmError) as caught:
        provider.chat(REQUEST)
    assert_clean(everything_about(caught.value))
    assert caught.value.__context__ is None
    assert_clean(caplog.text)


def test_the_router_logs_failures_without_key_material(caplog):
    caplog.set_level(logging.DEBUG)
    handler, _ = echoing(429)
    secrets = {}
    for pid in ("groq", "google", "cloudflare"):
        secrets.update(secrets_for(pid))
    registry = ProviderRegistry(CFG, secrets=secrets, transports={"*": httpx.MockTransport(handler)})
    router = LlmRouter(registry, DailyBudget(100, 100_000))
    with pytest.raises(AllProvidersFailedError) as caught:
        router.complete(ChatRequest(messages=[Message("user", "hi")]), mode="light", purpose="explain")
    assert len(caught.value.attempts) == 3
    assert_clean(everything_about(caught.value))
    assert sum("llm call failed" in r.getMessage() for r in caplog.records) == 3
    assert_clean(caplog.text)
    assert_clean(json.dumps(registry.status()))  # what the Lab page shows
    for row in registry.status():
        if row["health"]:
            assert row["health"]["error"] == "RateLimitError" and set(row["health"]) == {
                "ok", "checked_at", "latency_ms", "status", "error", "model",
            }  # fmt: skip


def test_log_records_from_any_logger_are_redacted_once_a_secret_is_registered(caplog):
    caplog.set_level(logging.DEBUG)
    secret = "registered-secret-value-1234567890"
    redact.install_log_redaction()
    redact.register_secret(secret)
    try:
        logging.getLogger("httpx").info("HTTP Request: POST https://api.test/v1?key=%s", secret)
        logging.getLogger("somewhere.else").warning(f"direct {secret} in the message")
        logging.getLogger("x").error("args %s and %d", {"authorization": f"Bearer {secret}"}, 3)
        text = caplog.text
        assert secret not in text and text.count(redact.REDACTED) == 3
        assert "args" in text and "and 3" in text  # the rest of the record survives
    finally:
        redact.forget_secret(secret)
    logging.getLogger("x").info("after forgetting: %s", "harmless")
    assert "harmless" in caplog.text


def test_scrub_removes_registered_values_and_anything_token_shaped():
    redact.register_secret(KEY)
    samples = [
        f"Incorrect API key provided: {KEY}.",
        "Incorrect API key provided: sk-ab***************************wxyz. Find yours at the console.",
        "Authorization: Bearer abc.def-ghi_jkl",
        "x-goog-api-key: AIzaShortish",
        "see https://api.test/v1/models?key="
        + "AIza"
        + "SyA1234567890abcdefghijklmnopqrstu",  # split so scanners ignore it
        "token=abcd1234 was rejected",
        "id 0123456789abcdef0123456789abcdef is not a valid account",
    ]
    for sample in samples:
        cleaned = redact.scrub(sample)
        assert redact.REDACTED in cleaned
        for leaked in (KEY, "sk-ab", "wxyz", "abc.def", "AIzaS", "abcd1234", "0123456789abcdef"):
            assert leaked not in cleaned, (sample, cleaned)
    assert redact.scrub("The model `x` does not exist") == "The model `x` does not exist"
    assert redact.scrub("line one\nline\ttwo \x1b[31m") == "line one line two [31m"
    assert len(redact.scrub("word " * 200)) <= 160
    assert redact.scrub(None) == ""
    redact.register_secret("abc")  # too short to be a secret; would blank ordinary words
    assert redact.scrub("abc is fine") == "abc is fine"


def test_the_http_client_logs_the_cloudflare_url_with_the_account_id_redacted(caplog):
    """Proof that the check above can fail: the HTTP library does log the request URL, and the URL of
    this provider holds the account id. What reaches the handlers has it replaced."""
    caplog.set_level(logging.INFO, logger="httpx")
    with pytest.raises(LlmError):
        provider_for("cloudflare", 500).chat(REQUEST)
    lines = [r.getMessage() for r in caplog.records if r.name == "httpx"]
    assert len(lines) == 1 and "/accounts/" + redact.REDACTED + "/ai/run/" in lines[0]
    assert ACCOUNT not in lines[0]
