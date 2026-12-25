"""Full mode: the assistant's bounded tool loop, its tools over the in-memory catalog, and the LLM
re-ranker as a pipeline stage. Providers are counting fakes."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from reco.llm import rerank, safety
from reco.llm.assistant import CART_NOTE, FINAL_NUDGE, SYSTEM, TOOLS, ShopperContext, Toolbox
from reco.llm.budget import RequestBudget
from reco.llm.settings import load_config
from reco.llm.testing import FakeProvider, fake_layer
from reco.llm.types import (
    AllProvidersFailedError,
    BudgetExceededError,
    LlmDisabledError,
    ProviderUnavailableError,
    ToolCall,
)
from reco.rerank.rules import RERANKERS
from reco.serving.engine import RecContext
from reco.serving.policy import load_policies

CFG = load_config()


def parsed(result: str) -> dict:
    return json.loads(result.split(safety.DATA_OPEN)[1].split(safety.DATA_CLOSE)[0])


def toolbox(catalog, recommend=None, **shopper) -> Toolbox:
    return Toolbox(catalog, recommend or (lambda surface, anchor, k: []), ShopperContext(**shopper))


@pytest.fixture()
def build():
    made = []

    def make(*providers, config=CFG, **kwargs):
        layer = fake_layer(list(providers), config, **kwargs)
        made.append(layer)
        return layer

    yield make
    for layer in made:
        layer.close()


def search(query: str, call_id: str = "c1", **args) -> ToolCall:
    return ToolCall(call_id, "search_products", {"query": query, **args})


# ------------------------------------------------------------------ the tools


def test_search_tool_reads_the_catalog_with_filters(tiny_catalog):
    box = toolbox(tiny_catalog)
    out = parsed(box.run(search("kettle", limit=4)))
    assert out["count"] == len(out["products"]) == 4
    assert all("kettle" in p["title"] for p in out["products"])
    assert set(out["products"][0]) == {"id", "title", "brand", "category", "price_usd", "rating", "ratings"}
    assert box.seen == [p["id"] for p in out["products"]]

    cheap = parsed(box.run(search("kettle", max_price=30, department="home", limit=50)))
    assert cheap["products"] and all(p["price_usd"] <= 30 for p in cheap["products"])
    assert all(tiny_catalog.depts[tiny_catalog.dept_idx[p["id"]]] == "home" for p in cheap["products"])
    assert len(cheap["products"]) <= box.max_items  # the limit is capped whatever the model asks for

    assert parsed(box.run(search("")))["error"] == "query is required"
    assert parsed(box.run(search("zzzzqqqq")))["products"] == []
    odd = parsed(
        box.run(search("kettle", max_price="cheap", min_rating=float("nan"), department=7, limit="many"))
    )
    assert odd["products"]  # unusable filter values are ignored, not fatal


def test_detail_compare_and_recently_viewed_tools(tiny_catalog):
    box = toolbox(tiny_catalog, history=[30, 31], viewed=[40, 41, 42])
    detail = parsed(box.run(ToolCall("1", "get_product", {"item_id": 12})))["product"]
    assert detail["id"] == 12 and detail["title"] == tiny_catalog.title[12] and "new_arrival" in detail
    assert parsed(box.run(ToolCall("2", "get_product", {"item_id": 10**9})))["error"]
    assert parsed(box.run(ToolCall("3", "get_product", {})))["error"]
    assert parsed(box.run(ToolCall("3", "get_product", {"item_id": True})))["error"]

    compared = parsed(box.run(ToolCall("4", "compare_products", {"item_ids": [12, 13, 13, 14, 10**9]})))
    assert [p["id"] for p in compared["products"]] == [12, 13, 14]
    prices = {p["id"]: p["price_usd"] for p in compared["products"]}
    assert compared["cheapest_id"] == min(prices, key=prices.get)
    assert compared["best_rated_id"] in prices
    assert parsed(box.run(ToolCall("5", "compare_products", {"item_ids": [12]})))["error"]
    assert parsed(box.run(ToolCall("6", "compare_products", {"item_ids": "12,13"})))["error"]

    recent = parsed(box.run(ToolCall("7", "recently_viewed", {"limit": 2})))
    assert [p["id"] for p in recent["products"]] == [42, 41]  # newest first
    departments = parsed(box.run(ToolCall("8", "list_departments", {})))["departments"]
    assert {d["slug"] for d in departments} == set(tiny_catalog.depts)
    assert parsed(box.run(ToolCall("9", "get_product", "not a dict")))["error"]  # arguments of the wrong type


def test_recommendation_tools_call_the_engine_with_the_right_surface(tiny_catalog, tiny_engine):
    history = [0, 1, 2, 3]

    def recommend(surface, anchor, k):
        return tiny_engine.recommend(
            RecContext(surface=surface, history=history, anchor_item=anchor, k=k)
        ).items

    box = toolbox(tiny_catalog, recommend, history=history)
    similar = parsed(
        box.run(ToolCall("1", "recommend_for_item", {"item_id": 0, "kind": "similar", "limit": 4}))
    )
    assert similar["kind"] == "similar" and similar["for_product"]["id"] == 0
    assert 0 < len(similar["products"]) <= 4 and 0 not in [p["id"] for p in similar["products"]]
    goes = parsed(box.run(ToolCall("2", "recommend_for_item", {"item_id": 0, "kind": "nonsense"})))
    assert goes["kind"] == "similar"  # an unknown kind falls back instead of failing
    personal = parsed(box.run(ToolCall("3", "recommend_for_shopper", {"limit": 3})))
    assert personal["based_on_recent_activity"] is True and len(personal["products"]) == 3
    assert all(tiny_catalog.valid(p["id"]) for p in personal["products"])
    assert parsed(box.run(ToolCall("4", "recommend_for_item", {"item_id": -1, "kind": "similar"})))["error"]


def test_add_to_cart_is_only_ever_a_suggestion(tiny_catalog):
    box = toolbox(tiny_catalog, cart=[9])
    assert parsed(box.run(ToolCall("1", "suggest_add_to_cart", {"item_id": 12})))[
        "error"
    ]  # not looked up yet
    box.run(ToolCall("2", "get_product", {"item_id": 12}))
    out = parsed(box.run(ToolCall("3", "suggest_add_to_cart", {"item_id": 12, "quantity": 99})))
    assert out["status"] == "suggested" and "Nothing was added" in out["note"]
    box.run(ToolCall("4", "suggest_add_to_cart", {"item_id": 12, "quantity": 1}))  # repeated: one suggestion
    box.run(ToolCall("5", "suggest_add_to_cart", {"item_id": 12, "quantity": "two"}))
    assert box.cart_suggestions == [(12, 5)]  # quantity capped at 5
    assert box.shopper.cart == [9]  # the shopper's cart is not something a tool can reach


# ------------------------------------------------------------------ the loop


def test_a_turn_runs_tools_then_answers_with_validated_items(tiny_catalog, build):
    kettles = tiny_catalog.search("kettle", limit=3).ids.tolist()
    fake = FakeProvider(
        "groq",
        [
            [search("kettle", limit=3)],
            [ToolCall("c2", "suggest_add_to_cart", {"item_id": kettles[1], "quantity": 2})],
            f"The first one [#{kettles[0]}] is the best rated. I have suggested [#{kettles[1]}] for your cart.",
        ],
        tokens=(100, 20),
    )
    layer = build(fake)
    box = toolbox(tiny_catalog)
    result = layer.assistant.reply(
        [("user", "I need a kettle")], box, mode="full", budget=layer.request_budget()
    )
    assert result.reply == "The first one is the best rated. I have suggested for your cart."
    assert result.items == kettles[:2]
    assert result.tool_calls == ["search_products", "suggest_add_to_cart"]
    assert result.cart_suggestions == [(kettles[1], 2)]
    assert (result.provider, result.model, result.llm_calls, result.tokens) == ("groq", "fake-model", 3, 360)

    assert fake.call_count == 3
    for call in fake.calls:
        assert call.system == SYSTEM and call.tools == TOOLS  # the tool list is sent on every step
        assert call.max_tokens == layer.assistant.max_tokens
    last = fake.calls[-1].messages
    assert [m.role for m in last] == ["user", "assistant", "tool", "assistant", "tool"]
    assert last[1].tool_calls[0].name == "search_products" and last[2].tool_call_id == "c1"
    assert (
        last[2].name == "search_products"
        and [p["id"] for p in parsed(last[2].content)["products"]] == kettles
    )
    assert layer.budget.snapshot()["requests_used"] == 3 and layer.budget.snapshot()["tokens_used"] == 360


def test_a_suggested_item_is_shown_even_when_the_reply_does_not_cite_it(tiny_catalog, build):
    fake = FakeProvider(
        "groq",
        [
            [ToolCall("a", "get_product", {"item_id": 7})],
            [ToolCall("b", "suggest_add_to_cart", {"item_id": 7})],
            "Done.",
        ],
    )
    result = build(fake).assistant.reply(
        [("user", "add item seven")],
        toolbox(tiny_catalog),
        mode="full",
        budget=RequestBudget(5, 8, 10_000, 60),
    )
    assert result.items == [7] and result.cart_suggestions == [(7, 1)] and result.reply == "Done."


def test_a_reply_that_claims_a_cart_change_the_model_never_asked_for_is_corrected(tiny_catalog, build):
    claims = FakeProvider("groq", [[search("kettle", limit=2)], "I have added the kettle [#2] to your cart."])
    result = build(claims).assistant.reply(
        [("user", "buy me a kettle")],
        toolbox(tiny_catalog),
        mode="full",
        budget=RequestBudget(5, 8, 10_000, 60),
    )
    assert result.cart_suggestions == []
    assert result.reply == f"I have added the kettle to your cart.\n\n{CART_NOTE}"
    assert CART_NOTE == "Nothing has been added to your cart."

    plain = FakeProvider("groq", "Kettles are in the Home department.")
    result = build(plain).assistant.reply(
        [("user", "where are kettles?")],
        toolbox(tiny_catalog),
        mode="full",
        budget=RequestBudget(5, 8, 10_000, 60),
    )
    assert CART_NOTE not in result.reply  # only when the reply talks about the cart


def test_the_loop_is_bounded_by_model_calls(tiny_catalog, build):
    fake = FakeProvider("groq", lambda request: [search("lamp", call_id=f"c{len(request.messages)}")])
    layer = build(fake)
    budget = layer.request_budget()
    result = layer.assistant.reply([("user", "lamps")], toolbox(tiny_catalog), mode="full", budget=budget)
    assert fake.call_count == budget.max_llm_calls == CFG.request_llm_calls  # it never stops by itself
    assert result.llm_calls == budget.max_llm_calls
    # no final text arrived, so the reply is the store's own words over what the tools found
    assert result.reply == "Here is what I found in the store for that."
    assert result.items and all("lamp" in tiny_catalog.title[i] for i in result.items)


def test_the_loop_is_bounded_by_tool_calls_and_nudges_once(tiny_catalog, build):
    many = [ToolCall(f"c{i}", "get_product", {"item_id": i}) for i in range(5)]
    fake = FakeProvider("groq", [many, many, "Here you go [#0]."])
    layer = build(fake)
    budget = RequestBudget(max_llm_calls=6, max_tool_calls=3, max_tokens=100_000, deadline_s=60)
    box = toolbox(tiny_catalog)
    result = layer.assistant.reply([("user", "show me things")], box, mode="full", budget=budget)
    assert result.tool_calls == ["get_product"] * 3 and box.seen == [0, 1, 2]  # only three were executed
    assert result.reply == "Here you go." and result.items == [0]

    second = fake.calls[1].messages
    refused = [parsed(m.content) for m in second if m.role == "tool"][3:]
    assert (
        refused == [{"error": "tool budget used up for this message"}] * 2
    )  # every call still gets a result
    assert second[-1].role == "user" and second[-1].content == FINAL_NUDGE
    third = fake.calls[2].messages
    assert sum(m.content == FINAL_NUDGE for m in third) == 1  # said once, not after every step
    assert all(parsed(m.content).get("error") for m in third[len(second) + 1 :] if m.role == "tool")


def test_the_loop_is_bounded_by_tokens_and_time(tiny_catalog, build):
    fake = FakeProvider("groq", lambda request: [search("lamp")], tokens=(900, 200))
    layer = build(fake)
    by_tokens = RequestBudget(max_llm_calls=50, max_tool_calls=50, max_tokens=2500, deadline_s=60)
    layer.assistant.reply([("user", "lamps")], toolbox(tiny_catalog), mode="full", budget=by_tokens)
    assert fake.call_count == 3  # 1100 tokens a step: the third step crosses 2500

    late = RequestBudget(max_llm_calls=50, max_tool_calls=50, max_tokens=10**9, deadline_s=60)
    late.started -= 120
    with pytest.raises(BudgetExceededError):
        layer.assistant.reply([("user", "lamps")], toolbox(tiny_catalog), mode="full", budget=late)
    assert fake.call_count == 3


def test_a_failure_before_any_answer_is_raised_and_one_after_ends_the_turn_gracefully(tiny_catalog, build):
    down = FakeProvider("groq", ProviderUnavailableError("groq", "down", 503))
    with pytest.raises(AllProvidersFailedError):
        build(down).assistant.reply(
            [("user", "lamps")], toolbox(tiny_catalog), mode="full", budget=RequestBudget(5, 8, 10_000, 60)
        )

    flaky = FakeProvider("groq", [[search("lamp", limit=2)], ProviderUnavailableError("groq", "down", 503)])
    result = build(flaky).assistant.reply(
        [("user", "lamps")], toolbox(tiny_catalog), mode="full", budget=RequestBudget(5, 8, 10_000, 60)
    )
    assert result.reply == "Here is what I found in the store for that." and len(result.items) == 2
    assert flaky.call_count == 2


def test_a_turn_stays_with_the_provider_that_answered_its_first_step(tiny_catalog, build):
    order = CFG.ordered()
    first = FakeProvider(order[0], [ProviderUnavailableError(order[0], "down", 503), "never reached"])
    second = FakeProvider(order[1], [[search("lamp")], "Found some [#4]."])
    layer = build(first, second)
    result = layer.assistant.reply(
        [("user", "lamps")], toolbox(tiny_catalog), mode="full", budget=layer.request_budget()
    )
    assert result.provider == order[1] and (first.call_count, second.call_count) == (1, 2)
    # the tool-call turn went back to the provider that produced it
    assert second.calls[1].messages[1].raw_provider == order[1]


def test_the_assistant_makes_no_call_outside_full_mode(tiny_catalog, build):
    fake = FakeProvider("groq", "hello")
    layer = build(fake)
    for mode in ("off", "light"):
        with pytest.raises(LlmDisabledError):
            layer.assistant.reply(
                [("user", "hi")], toolbox(tiny_catalog), mode=mode, budget=layer.request_budget()
            )
    assert fake.call_count == 0
    with pytest.raises(ValueError):
        layer.assistant.reply(
            [("assistant", "hi")], toolbox(tiny_catalog), mode="full", budget=layer.request_budget()
        )
    with pytest.raises(ValueError):
        layer.assistant.reply(
            [("user", " \x00 ")], toolbox(tiny_catalog), mode="full", budget=layer.request_budget()
        )
    assert fake.call_count == 0


def test_only_recent_history_is_sent(tiny_catalog, build):
    fake = FakeProvider("groq", "ok then")
    layer = build(fake)
    history = [("user" if i % 2 == 0 else "assistant", f"message {i}") for i in range(41)]
    layer.assistant.reply(history, toolbox(tiny_catalog), mode="full", budget=layer.request_budget())
    sent = fake.calls[0].messages
    assert (
        len(sent) <= layer.assistant.history and sent[0].role == "user" and sent[-1].content == "message 40"
    )


# ------------------------------------------------------------------ the re-ranker


def reverse_order(request) -> str:
    shown = parsed(request.messages[0].content)["candidates"]
    return json.dumps({"order": [c["n"] for c in reversed(shown)]})


def test_the_reranker_does_nothing_and_calls_nothing_unless_the_mode_is_full(tiny_catalog, build):
    fake = FakeProvider("groq", reverse_order)
    layer = build(fake)
    ids = np.arange(40, 80, dtype=np.int64)
    scores = np.linspace(5.0, 1.0, len(ids))
    for mode in ("off", "light"):
        with rerank.rerank_scope(mode, [1, 2, 3]):
            out_ids, out_scores = layer.reranker(ids, scores, tiny_catalog, {"k": 10})
        assert out_ids is ids and out_scores is scores
    # with no session scope the deployment's mode decides, and the default is off
    out_ids, _ = layer.reranker(ids, scores, tiny_catalog, {"k": 10})
    assert out_ids is ids and fake.call_count == 0
    assert not layer.reranker.rerank(ids[:5].tolist(), [], tiny_catalog, mode="light").applied
    assert fake.call_count == 0  # the router refused before any provider was reached


def test_the_reranker_reorders_the_head_once_and_caches_the_answer(tiny_catalog, build):
    fake = FakeProvider("groq", reverse_order)
    layer = build(fake, default_mode=lambda: "full")
    top_n = layer.reranker.top_n
    ids = np.arange(40, 40 + top_n + 15, dtype=np.int64)
    scores = np.linspace(5.0, 1.0, len(ids))

    with rerank.rerank_scope("full", [1, 2, 3, 10**9]):
        out_ids, out_scores = layer.reranker(ids, scores, tiny_catalog, {"k": 10})
    assert out_ids[:top_n].tolist() == ids[:top_n][::-1].tolist()  # the model's order, mapped back to ids
    assert out_ids[top_n:].tolist() == ids[top_n:].tolist() and out_scores.tolist() == scores.tolist()
    assert ids[0] == 40  # the input array was not modified
    assert fake.call_count == 1

    sent = fake.calls[0]
    assert sent.system == rerank.SYSTEM and sent.json_mode and sent.temperature == 0.0
    assert sent.max_tokens == layer.reranker.max_tokens and sent.timeout_s == layer.reranker.timeout_s
    payload = parsed(sent.messages[0].content)
    assert len(payload["candidates"]) == top_n  # only the head is shown, so the cost is bounded
    assert [r["title"] for r in payload["shopper_recent_products"]] == [
        tiny_catalog.title[i] for i in (1, 2, 3)
    ]

    with rerank.rerank_scope("full", [1, 2, 3]):
        again, _ = layer.reranker(ids, scores, tiny_catalog, {"k": 10})
    assert again.tolist() == out_ids.tolist() and fake.call_count == 1  # same shopper and candidates: cached
    with rerank.rerank_scope("full", [7, 8]):
        layer.reranker(ids, scores, tiny_catalog, {"k": 10})
    assert fake.call_count == 2  # another shopper is another question

    # without a scope the engine's context and the deployment default are used
    out, _ = layer.reranker(ids, scores, tiny_catalog, {"seed_items": [1, 2, 3]})
    assert out.tolist() == out_ids.tolist() and fake.call_count == 2
    assert (layer.reranker.applied, layer.reranker.skipped) == (4, 0)


def test_a_shuffled_prompt_hides_the_incoming_rank_and_maps_back_correctly(tiny_catalog, build):
    fake = FakeProvider("groq", '{"order": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]}')
    layer = build(fake, config=replace(CFG, full={**CFG.full, "rerank_shuffle": True}))
    assert layer.reranker.shuffle is True
    candidates = list(range(60, 72))
    outcome = layer.reranker.rerank(candidates, [1], tiny_catalog, mode="full")
    shown = [row["title"] for row in parsed(fake.calls[0].messages[0].content)["candidates"]]
    assert shown != [tiny_catalog.title[i] for i in candidates]  # not the incoming order
    assert sorted(shown) == sorted(tiny_catalog.title[i] for i in candidates)
    # the model answered "as shown", so the result is the shown order, as item ids
    assert [tiny_catalog.title[i] for i in outcome.order] == shown and outcome.applied
    # the shuffle is fixed per candidate set and shopper: the same request is the same prompt
    layer.reranker.cache = None
    layer.reranker.rerank(candidates, [1], tiny_catalog, mode="full")
    assert fake.calls[1].messages[0].content == fake.calls[0].messages[0].content


@pytest.mark.parametrize(
    "answer",
    [
        ProviderUnavailableError("groq", "down", 503),
        "I would rather not rank these.",
        '{"order": "1, 2, 3"}',
        '{"order": []}',
        '{"order": [1, 2]}',
        '{"ranking": [3, 2, 1]}',
    ],
)
def test_any_reranker_failure_returns_the_input_order(tiny_catalog, build, answer):
    fake = FakeProvider("groq", answer)
    layer = build(fake)
    ids = np.arange(40, 60, dtype=np.int64)
    scores = np.linspace(5.0, 1.0, len(ids))
    with rerank.rerank_scope("full", [1, 2]):
        out_ids, out_scores = layer.reranker(ids, scores, tiny_catalog, {})
    assert out_ids is ids and out_scores is scores
    assert fake.call_count == 1 and layer.reranker.skipped == 1 and layer.reranker.applied == 0
    assert layer.cache.stats()["writes"] == 0  # a failure is not cached


def test_the_reranker_spends_nothing_once_the_daily_budget_is_gone(tiny_catalog, build):
    fake = FakeProvider("groq", reverse_order)
    layer = build(fake, config=replace(CFG, day_requests=1))
    ids = np.arange(40, 60, dtype=np.int64)
    scores = np.linspace(5.0, 1.0, len(ids))
    for history in ([1], [2], [3]):
        with rerank.rerank_scope("full", history):
            layer.reranker(ids, scores, tiny_catalog, {})
    assert fake.call_count == 1 and (layer.reranker.applied, layer.reranker.skipped) == (1, 2)


def test_short_lists_are_left_alone(tiny_catalog, build):
    fake = FakeProvider("groq", reverse_order)
    layer = build(fake)
    ids = np.array([5, 6], dtype=np.int64)
    with rerank.rerank_scope("full", [1]):
        assert layer.reranker(ids, np.array([2.0, 1.0]), tiny_catalog, {})[0] is ids
    assert fake.call_count == 0


# ------------------------------------------------------------------ in the pipeline


def test_the_llm_policy_is_opt_in_and_no_surface_uses_it_by_default():
    book = load_policies()
    policy = book.get("for_you_llm")
    assert policy is not None and policy.rerankers[-1] == "llm" and policy.family == "llm"
    for surface, policy_id in book.defaults.items():
        assert "llm" not in book.get(policy_id).rerankers, surface
    assert [p.id for p in book.policies.values() if "llm" in p.rerankers] == ["for_you_llm"]


def test_the_engine_runs_the_llm_reranker_only_for_the_opt_in_policy_in_full_mode(
    tiny_catalog, tiny_engine, build
):
    fake = FakeProvider("groq", reverse_order)
    layer = build(fake)
    assert "llm" not in RERANKERS
    history = list(range(0, 12))

    def recommend(policy_id, mode):
        ctx = RecContext(
            surface="home_for_you", history=history, policy_id=policy_id, k=8, seed=7, trace=True
        )
        with rerank.rerank_scope(mode, history):
            return tiny_engine.recommend(ctx)

    without = recommend(
        "for_you_llm", "full"
    )  # not registered: the stage is skipped, the policy still serves
    assert without.items and fake.call_count == 0

    rerank.register(layer.reranker)
    try:
        assert RERANKERS["llm"] is layer.reranker
        for policy_id, mode in (("for_you", "full"), ("for_you_llm", "off"), ("for_you_llm", "light")):
            slate = recommend(policy_id, mode)
            assert slate.items and fake.call_count == 0, (policy_id, mode)

        slate = recommend("for_you_llm", "full")
        assert fake.call_count == 1 and layer.reranker.applied == 1
        assert len(slate.items) == 8 and len(set(slate.items)) == 8
        assert all(tiny_catalog.valid(i) for i in slate.items)
        assert slate.policy.id == "for_you_llm"
        # exploration still applies after the model: propensities are logged as for any policy
        assert slate.propensities is not None and len(slate.propensities) == 8
        assert all(0.0 < p <= 1.0 for p in slate.propensities)
    finally:
        rerank.unregister()
    assert "llm" not in RERANKERS
