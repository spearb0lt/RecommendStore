"""The router, the budgets and the cache: what each mode may call, fallback order, cooldowns, budget
exhaustion and cache hits and misses. Providers are counting fakes."""

from __future__ import annotations

from dataclasses import replace

import pytest

from reco.llm.budget import DailyBudget, RequestBudget
from reco.llm.cache import ResponseCache, SqliteStore, cache_key, prompt_hash
from reco.llm.router import FULL_PURPOSES, LIGHT_PURPOSES, LlmRouter, allowed
from reco.llm.settings import load_config
from reco.llm.testing import FakeProvider, fake_layer, fake_registry
from reco.llm.types import (
    AllProvidersFailedError,
    AuthError,
    BadRequestError,
    BudgetExceededError,
    ChatRequest,
    ChatResponse,
    LlmDisabledError,
    LlmTimeoutError,
    Message,
    NotConfiguredError,
    ProviderUnavailableError,
    RateLimitError,
    ToolCall,
    ToolSpec,
    Usage,
)

CFG = load_config()
TOOL = ToolSpec("noop", "Does nothing.", {"type": "object", "properties": {}})


def ask(**kwargs) -> ChatRequest:
    return ChatRequest(messages=[Message("user", "hi")], **kwargs)


def router_of(
    *providers: FakeProvider, config=CFG, budget: DailyBudget | None = None, secrets=None
) -> LlmRouter:
    registry = fake_registry({p.id: p for p in providers}, config, secrets)
    return LlmRouter(registry, budget or DailyBudget(1000, 1_000_000), config)


# ------------------------------------------------------------------ modes


@pytest.mark.parametrize("purpose", sorted(FULL_PURPOSES | {"anything"}))
def test_off_mode_reaches_no_provider_for_any_purpose(purpose):
    fake = FakeProvider("groq")
    router = router_of(fake)
    with pytest.raises(LlmDisabledError):
        router.complete(ask(), mode="off", purpose=purpose)
    with pytest.raises(LlmDisabledError):
        router.complete(ask(), mode="off", purpose=purpose, provider="groq")
    with pytest.raises(LlmDisabledError):
        router.complete(ask(), mode="off", purpose=purpose, byok=FakeProvider("openai"))
    assert fake.call_count == 0 and router.calls == 0
    assert router.budget.snapshot()["requests_used"] == 0  # nothing was even reserved


def test_light_mode_allows_the_light_features_only():
    fake = FakeProvider("groq")
    router = router_of(fake)
    for purpose in sorted(FULL_PURPOSES - LIGHT_PURPOSES):
        assert not allowed("light", purpose)
        with pytest.raises(LlmDisabledError):
            router.complete(ask(), mode="light", purpose=purpose)
    assert fake.call_count == 0
    for purpose in sorted(LIGHT_PURPOSES):
        assert router.complete(ask(), mode="light", purpose=purpose).text == "ok"
    for purpose in sorted(FULL_PURPOSES):
        assert router.complete(ask(), mode="full", purpose=purpose).text == "ok"
    assert fake.call_count == len(LIGHT_PURPOSES) + len(FULL_PURPOSES)
    assert not allowed("full", "unknown") and not allowed("nonsense", "explain")


def test_defaults_from_the_config_are_applied_to_a_request():
    fake = FakeProvider("groq")
    router_of(fake).complete(ask(), mode="light", purpose="explain")
    sent = fake.calls[0]
    assert (sent.max_tokens, sent.temperature) == (CFG.max_tokens, CFG.temperature)


# ------------------------------------------------------------------ fallback


def test_fallback_follows_the_configured_order():
    order = CFG.ordered()
    first, second, third = (FakeProvider(pid, f"from {pid}") for pid in order[:3])
    router = router_of(third, first, second)  # registration order does not matter
    assert router.candidates() == order[:3] and router.active_provider() == order[0]
    assert router.complete(ask(), mode="light", purpose="explain").provider == order[0]
    assert (first.call_count, second.call_count, third.call_count) == (1, 0, 0)


def test_a_failing_provider_is_skipped_for_the_next_configured_one():
    order = CFG.ordered()
    down = FakeProvider(order[0], ProviderUnavailableError(order[0], "boom", 503))
    up = FakeProvider(order[1], "second answers")
    router = router_of(down, up)
    out = router.complete(ask(), mode="light", purpose="explain")
    assert (out.text, out.provider) == ("second answers", order[1])
    assert (down.call_count, up.call_count) == (1, 1)
    status = {row["id"]: row["health"] for row in router.registry.status()}
    assert status[order[0]]["ok"] is False and status[order[0]]["error"] == "ProviderUnavailableError"
    assert status[order[0]]["status"] == 503 and status[order[1]]["ok"] is True
    # an outage is not rested: the next call tries the first provider again
    router.complete(ask(), mode="light", purpose="explain")
    assert (down.call_count, up.call_count) == (2, 2)
    assert router.stats() == {"calls": 4, "failures": 2, "resting": []}


def test_an_empty_completion_counts_as_a_failure_and_the_next_provider_is_asked():
    order = CFG.ordered()
    thinker = FakeProvider(
        order[0], ChatResponse("  ", order[0], "m", usage=Usage(900, 1536), finish_reason="length")
    )
    answers = FakeProvider(order[1], "a real answer")
    router = router_of(thinker, answers)
    assert router.complete(ask(), mode="light", purpose="explain").text == "a real answer"
    assert (thinker.call_count, answers.call_count) == (1, 1)
    health = {row["id"]: row["health"] for row in router.registry.status()}
    assert health[order[0]]["ok"] is False and health[order[0]]["error"] == "InvalidResponseError"
    assert router.budget.snapshot()["tokens_used"] == 2436 + 15  # the wasted tokens are still counted

    alone = router_of(FakeProvider(order[0], ""))
    with pytest.raises(AllProvidersFailedError) as caught:
        alone.complete(ask(), mode="light", purpose="explain")
    assert caught.value.attempts == [(order[0], "invalid response", 200)]
    # a refusal and a tool call are answers, not failures
    refusal = ChatResponse("", order[0], "m", finish_reason="refusal")
    assert (
        router_of(FakeProvider(order[0], refusal)).complete(ask(), mode="light", purpose="explain") is refusal
    )
    calls = [ToolCall("c1", "noop", {})]
    tool_reply = router_of(FakeProvider(order[0], [calls])).complete(
        ask(tools=(TOOL,)), mode="full", purpose="assistant"
    )
    assert tool_reply.tool_calls == tuple(calls)


def test_unconfigured_providers_are_never_tried():
    order = CFG.ordered()
    unconfigured = FakeProvider(order[0], "never", configured=False)
    real = FakeProvider(order[4], "fifth in line")
    router = router_of(unconfigured, real)
    assert router.registry.configured() == [order[4]]
    assert router.complete(ask(), mode="light", purpose="explain").text == "fifth in line"
    assert unconfigured.call_count == 0


def test_a_rejected_key_a_rate_limit_or_a_timeout_rests_the_provider():
    order = CFG.ordered()
    for error in (
        AuthError(order[0], "", 401),
        RateLimitError(order[0], "slow down", 429, retry_after=30),
        LlmTimeoutError(order[0], "no response within 20 s"),
    ):
        limited = FakeProvider(order[0], error)
        backup = FakeProvider(order[1], "backup")
        router = router_of(limited, backup)
        for _ in range(3):
            assert router.complete(ask(), mode="light", purpose="explain").provider == order[1]
        assert (limited.call_count, backup.call_count) == (1, 3)
        assert router.stats()["resting"] == [order[0]] and router.active_provider() == order[1]
        router._cooldown[order[0]] = 0.0  # the rest is over
        router.complete(ask(), mode="light", purpose="explain")
        assert limited.call_count == 2


def test_a_timeout_caused_by_the_requests_own_deadline_does_not_rest_the_provider():
    order = CFG.ordered()
    slow = FakeProvider(order[0], LlmTimeoutError(order[0], "no response within 2 s"))
    router = router_of(slow, FakeProvider(order[1], "backup"))
    nearly_out = RequestBudget(max_llm_calls=5, max_tool_calls=5, max_tokens=10_000, deadline_s=60)
    nearly_out.started -= 58  # two seconds left: the provider was not given its normal time
    router.complete(ask(), mode="full", purpose="assistant", request_budget=nearly_out)
    assert router.stats()["resting"] == [] and slow.call_count == 1


def test_when_every_provider_fails_the_error_lists_the_attempts():
    order = CFG.ordered()
    fakes = [
        FakeProvider(pid, ProviderUnavailableError(pid, "down", 500 + i)) for i, pid in enumerate(order[:5])
    ]
    router = router_of(*fakes)
    with pytest.raises(AllProvidersFailedError) as caught:
        router.complete(ask(), mode="full", purpose="assistant")
    assert caught.value.attempts == [(pid, "unavailable", 500 + i) for i, pid in enumerate(order[:3])]
    assert [f.call_count for f in fakes] == [1, 1, 1, 0, 0]  # max_attempts bounds the fan-out
    assert CFG.max_attempts == 3

    resting = router_of(FakeProvider(order[0], AuthError(order[0], "", 401)))
    with pytest.raises(AllProvidersFailedError):
        resting.complete(ask(), mode="light", purpose="explain")
    with pytest.raises(AllProvidersFailedError) as caught:
        resting.complete(ask(), mode="light", purpose="explain")
    assert caught.value.attempts == [(order[0], "resting", None)]


def test_nothing_configured_is_its_own_error_and_not_a_crash():
    router = router_of()
    assert router.registry.configured() == [] and router.active_provider() is None
    with pytest.raises(NotConfiguredError):
        router.complete(ask(), mode="full", purpose="assistant")


def test_a_pinned_provider_is_used_alone():
    order = CFG.ordered()
    first = FakeProvider(order[0], "first")
    pinned = FakeProvider(order[2], BadRequestError(order[2], "nope", 400))
    router = router_of(first, pinned, FakeProvider(order[3], "x", configured=False))
    with pytest.raises(AllProvidersFailedError) as caught:
        router.complete(ask(), mode="light", purpose="explain", provider=order[2])
    assert caught.value.attempts == [(order[2], "bad request", 400)]
    assert (first.call_count, pinned.call_count) == (0, 1)  # no fallback from a pinned provider
    with pytest.raises(NotConfiguredError):
        router.complete(ask(), mode="light", purpose="explain", provider=order[3])
    with pytest.raises(NotConfiguredError):
        router.complete(ask(), mode="light", purpose="explain", provider="no-such-provider")


def test_llm_provider_in_the_keys_file_goes_first():
    order = CFG.ordered()
    last = order[-1]
    fakes = [FakeProvider(order[0], "a"), FakeProvider(last, "preferred")]
    router = router_of(*fakes, secrets={"LLM_PROVIDER": last})
    assert router.registry.order[0] == last
    assert router.complete(ask(), mode="light", purpose="explain").text == "preferred"


def test_a_request_with_tools_skips_providers_that_cannot_call_them():
    order = CFG.ordered()
    config = replace(
        CFG, providers={**CFG.providers, order[0]: replace(CFG.providers[order[0]], supports_tools=False)}
    )
    no_tools = FakeProvider(order[0], "text only")
    tools = FakeProvider(order[1], "with tools")
    router = router_of(no_tools, tools, config=config)
    assert router.complete(ask(tools=(TOOL,)), mode="full", purpose="assistant").text == "with tools"
    assert router.complete(ask(), mode="full", purpose="assistant").text == "text only"


# ------------------------------------------------------------------ budgets


def test_the_daily_request_budget_stops_calls_before_they_are_sent():
    fake = FakeProvider("groq")
    router = router_of(fake, budget=DailyBudget(max_requests=3, max_tokens=1_000_000))
    for _ in range(3):
        router.complete(ask(), mode="light", purpose="explain")
    with pytest.raises(BudgetExceededError):
        router.complete(ask(), mode="light", purpose="explain")
    assert fake.call_count == 3 and router.budget.exhausted()
    assert router.budget.snapshot()["requests_used"] == 3


def test_failed_attempts_count_against_the_daily_budget():
    order = CFG.ordered()
    down = FakeProvider(order[0], ProviderUnavailableError(order[0], "x", 500))
    up = FakeProvider(order[1])
    router = router_of(down, up, budget=DailyBudget(max_requests=3, max_tokens=1_000_000))
    router.complete(ask(), mode="light", purpose="explain")  # two requests: one failed, one answered
    with pytest.raises(BudgetExceededError):
        router.complete(ask(), mode="light", purpose="explain")  # the third is spent on the failure
    assert (down.call_count, up.call_count) == (2, 1)
    assert router.budget.snapshot()["by_provider"] == {order[0]: 2, order[1]: 1}


def test_the_daily_token_budget_is_enforced():
    fake = FakeProvider("groq", tokens=(60, 40))
    router = router_of(fake, budget=DailyBudget(max_requests=100, max_tokens=250))
    for _ in range(3):
        router.complete(ask(), mode="light", purpose="explain")
    assert router.budget.snapshot()["tokens_used"] == 300
    with pytest.raises(BudgetExceededError):
        router.complete(ask(), mode="light", purpose="explain")
    assert fake.call_count == 3


def test_a_provider_with_its_own_daily_cap_is_passed_over_once_it_is_reached():
    order = CFG.ordered()
    capped = FakeProvider(order[0], "capped")
    other = FakeProvider(order[1], "other")
    budget = DailyBudget(100, 1_000_000, provider_requests={order[0]: 2})
    router = router_of(capped, other, budget=budget)
    answers = [router.complete(ask(), mode="light", purpose="explain").text for _ in range(4)]
    assert answers == ["capped", "capped", "other", "other"]
    assert not budget.provider_allowed(order[0]) and budget.provider_allowed(order[1])


def test_the_config_caps_the_providers_with_small_free_allowances():
    layer = fake_layer([])
    try:
        caps = layer.budget.provider_requests
        assert caps == {p: s.daily_requests for p, s in CFG.providers.items() if s.daily_requests is not None}
        assert caps and all(0 < cap < CFG.day_requests for cap in caps.values())
        assert layer.budget.max_requests == CFG.day_requests and layer.budget.max_tokens == CFG.day_tokens
    finally:
        layer.close()


def test_the_budget_resets_on_a_new_utc_day_and_survives_a_restart(tmp_path):
    today = ["2026-12-25"]
    path = tmp_path / "llm" / "usage.json"
    budget = DailyBudget(2, 1000, path=path, clock=lambda: today[0])
    budget.reserve("groq")
    budget.reserve("groq")
    budget.record_tokens(120)
    with pytest.raises(BudgetExceededError):
        budget.reserve("groq")

    restarted = DailyBudget(2, 1000, path=path, clock=lambda: today[0])
    snapshot = restarted.snapshot()
    assert (snapshot["requests_used"], snapshot["tokens_used"], snapshot["by_provider"]) == (
        2,
        120,
        {"groq": 2},
    )
    with pytest.raises(BudgetExceededError):
        restarted.reserve("groq")  # a restart does not hand out a second allowance

    today[0] = "2026-12-26"
    assert not restarted.exhausted()
    restarted.reserve("groq")
    assert restarted.snapshot() == {
        "day": "2026-12-26",
        "requests_used": 1,
        "requests_limit": 2,
        "tokens_used": 0,
        "tokens_limit": 1000,
        "by_provider": {"groq": 1},
    }
    path.write_text("not json", encoding="utf-8")
    assert DailyBudget(2, 1000, path=path, clock=lambda: today[0]).snapshot()["requests_used"] == 0


def test_the_per_request_budget_bounds_calls_tokens_and_time():
    fake = FakeProvider("groq", tokens=(30, 20))
    router = router_of(fake)
    budget = RequestBudget(max_llm_calls=2, max_tool_calls=1, max_tokens=10_000, deadline_s=60)
    router.complete(ask(), mode="full", purpose="assistant", request_budget=budget)
    router.complete(ask(), mode="full", purpose="assistant", request_budget=budget)
    assert (budget.llm_calls, budget.tokens) == (2, 100)
    with pytest.raises(BudgetExceededError):
        router.complete(ask(), mode="full", purpose="assistant", request_budget=budget)
    assert fake.call_count == 2

    by_tokens = RequestBudget(max_llm_calls=10, max_tool_calls=1, max_tokens=50, deadline_s=60)
    router.complete(ask(), mode="full", purpose="assistant", request_budget=by_tokens)
    assert not by_tokens.can_call_llm()

    late = RequestBudget(max_llm_calls=10, max_tool_calls=1, max_tokens=10_000, deadline_s=60)
    late.started -= 61
    with pytest.raises(BudgetExceededError):
        router.complete(ask(), mode="full", purpose="assistant", request_budget=late)

    nearly = RequestBudget(max_llm_calls=10, max_tool_calls=1, max_tokens=10_000, deadline_s=60)
    nearly.started -= 55
    router.complete(ask(timeout_s=30), mode="full", purpose="assistant", request_budget=nearly)
    assert 1.0 <= fake.calls[-1].timeout_s <= 5.0  # a call cannot outlive the request's deadline


def test_a_visitor_key_is_used_alone_and_does_not_draw_on_the_owner_budget():
    owner = FakeProvider("groq", "owner")
    visitor = FakeProvider("openai", "visitor", tokens=(500, 500))
    router = router_of(owner, budget=DailyBudget(max_requests=1, max_tokens=100))
    request_budget = RequestBudget(5, 5, 10_000, 60)
    out = router.complete(
        ask(), mode="full", purpose="assistant", byok=visitor, request_budget=request_budget
    )
    assert out.text == "visitor" and owner.call_count == 0
    assert router.budget.snapshot()["requests_used"] == 0 and router.budget.snapshot()["tokens_used"] == 0
    assert request_budget.tokens == 1000  # the per-request bound still applies
    assert all(row["health"] is None for row in router.registry.status())  # nor is it recorded as health

    failing = FakeProvider("openai", AuthError("openai", "", 401))
    with pytest.raises(AuthError):
        router.complete(ask(), mode="full", purpose="assistant", byok=failing)
    assert owner.call_count == 0  # a visitor's bad key never falls back to the owner's keys


# ------------------------------------------------------------------ cache


def test_cache_hit_and_miss_counters_and_lru_eviction():
    cache = ResponseCache(max_entries=2)
    assert cache.get("a") is None
    cache.put("a", "1")
    cache.put("b", "2")
    assert cache.get("a") == "1"  # refreshes "a", so "b" is now the oldest
    cache.put("c", "3")
    assert cache.get("b") is None and cache.get("a") == "1" and cache.get("c") == "3"
    assert cache.stats() == {
        "entries": 2,
        "max_entries": 2,
        "hits": 3,
        "misses": 2,
        "writes": 3,
        "persistent": False,
    }


def test_cache_entries_expire(monkeypatch):
    import reco.llm.cache as cache_module

    now = [1_000_000.0]
    monkeypatch.setattr(cache_module.time, "time", lambda: now[0])
    cache = ResponseCache(ttl_s=100)
    cache.put("k", "v")
    now[0] += 99
    assert cache.get("k") == "v"
    now[0] += 2
    assert cache.get("k") is None and cache.stats()["entries"] == 0


def test_the_persistent_cache_survives_a_restart_and_honours_the_ttl(tmp_path, monkeypatch):
    import reco.llm.cache as cache_module

    now = [2_000_000.0]
    monkeypatch.setattr(cache_module.time, "time", lambda: now[0])
    path = tmp_path / "llm" / "cache.sqlite"
    first = ResponseCache(ttl_s=100, store=SqliteStore(path))
    first.put("k", "kept")
    first.put("empty", "")  # a remembered failure is a hit too
    first.close()

    second = ResponseCache(ttl_s=100, store=SqliteStore(path))
    assert second.stats()["persistent"] is True and second.stats()["entries"] == 0
    assert second.get("k") == "kept" and second.get("empty") == "" and second.get("other") is None
    assert (second.hits, second.misses) == (2, 1)
    second.close()

    now[0] += 101
    third = ResponseCache(ttl_s=100, store=SqliteStore(path))
    assert third.get("k") is None
    third.close()


def test_the_cache_key_holds_task_mode_prompt_hash_and_item_ids_but_no_provider():
    digest = prompt_hash("explain-v1", "similar", "A lamp")
    key = cache_key("explain", "light", digest, [7, 12])
    assert key == f"explain:light:{digest}:7,12"
    assert key != cache_key("explain", "full", digest, [7, 12])
    assert key != cache_key("explain", "light", digest, [12, 7])
    assert key != cache_key("bundle", "light", digest, [7, 12])
    assert prompt_hash("a", ["b", 1]) == prompt_hash("a", ["b", 1]) != prompt_hash("a", ["b", 2])
    for provider in CFG.providers:
        assert provider not in key  # an answer is reused whichever provider wrote it
