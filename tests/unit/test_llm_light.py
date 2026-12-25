"""Light mode: grounded "why this" explanations and bundle names, served from templates and the
cache, with the model asked off the request path. Providers are counting fakes."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import replace

import pytest

from reco.llm import safety
from reco.llm.light import (
    EXPLAIN_SYSTEM,
    BackgroundFiller,
    bundle_facts,
    facts_for,
)
from reco.llm.settings import load_config
from reco.llm.testing import FakeProvider, fake_layer
from reco.llm.types import ChatRequest, ProviderUnavailableError

CFG = load_config()


def entries(request: ChatRequest) -> list[dict]:
    """The data section of a light-mode prompt, parsed back."""
    text = request.messages[-1].content
    assert text.count(safety.DATA_OPEN) == 1 and text.count(safety.DATA_CLOSE) == 1
    return json.loads(text.split(safety.DATA_OPEN)[1].split(safety.DATA_CLOSE)[0])


def good_explanations(request: ChatRequest) -> str:
    return json.dumps(
        {
            "explanations": [
                {"n": e["n"], "text": f"Chosen for you because of entry {e['reason']}"}
                for e in entries(request)
            ]
        }
    )


def good_names(request: ChatRequest) -> str:
    return json.dumps({"names": [{"n": e["n"], "text": "Desk Starter Set"} for e in entries(request)]})


def slate_facts(catalog, items, anchor=0, retrievers=("rp3beta",)):
    return [
        facts_for(catalog, i, [anchor], anchor, retrievers, "For you", "Recommended for you") for i in items
    ]


@pytest.fixture()
def layer_with():
    made = []

    def build(script, **kwargs):
        fake = FakeProvider("groq", script)
        layer = fake_layer([fake], **kwargs)
        made.append(layer)
        return layer, fake

    yield build
    for layer in made:
        layer.close()


# ------------------------------------------------------------------ facts and templates


def test_facts_come_from_the_engine_and_the_catalog_only(tiny_catalog):
    cat = tiny_catalog
    same_shelf_and_brand = facts_for(cat, 6, [0], 0, ["itemknn"], "Similar items", "Similar")
    assert (same_shelf_and_brand.anchor_id, same_shelf_and_brand.shared_brand) == (0, "Acme")
    assert same_shelf_and_brand.shared_category == cat.cat_name[int(cat.cat[6])]
    assert same_shelf_and_brand.reason() == "similar"
    assert (
        same_shelf_and_brand.template()
        == f"Like {cat.title[0]}: also from Acme, in {cat.cat_name[int(cat.cat[6])]}."
    )

    sibling_shelf = facts_for(
        cat, 1, [0], 0, ["copurchase", "rp3beta", "copurchase"], "Complements", "Goes with"
    )
    assert sibling_shelf.retrievers == ("copurchase", "rp3beta") and sibling_shelf.copurchase
    assert (
        sibling_shelf.shared_category == cat.cat_name[int(cat.cat_l1[1])]
        and sibling_shelf.shared_brand is None
    )
    assert sibling_shelf.template() == f"Shoppers often buy this together with {cat.title[0]}."

    unrelated = facts_for(cat, 200, [0], 0, ["als"], "For you", "For you")
    assert (unrelated.shared_category, unrelated.shared_brand, unrelated.reason()) == (None, None, "related")
    popular = facts_for(cat, 5, [], None, ["trending", "popular"], "Trending", "Trending now")
    assert popular.anchor_id is None and popular.reason() == "popular"
    assert popular.template() == f"Popular with shoppers right now in {cat.cat_name[int(cat.cat[5])]}."
    cold = facts_for(cat, 5, [], None, ["als"], "For you", "For you")
    assert cold.template() == "Picked by the For you recommender from your recent activity."

    # with no anchor in the request, the most recent seed sharing a shelf or brand is the anchor
    inferred = facts_for(cat, 6, [200, 0, 201], None, ["rp3beta"], "For you", "For you")
    assert inferred.anchor_id == 0
    # an item is never its own anchor, and ids outside the catalog are ignored
    assert facts_for(cat, 6, [6, 10**9], None, ["rp3beta"], "For you", "For you").anchor_id is None

    payload = same_shelf_and_brand.payload(3)
    assert set(payload) == {
        "n", "product", "category", "reason", "recommender", "anchor_product", "shared_category", "shared_brand",
    }  # fmt: skip
    assert "price" not in json.dumps(payload) and "rating" not in json.dumps(
        payload
    )  # nothing to invent from


# ------------------------------------------------------------------ explanations


def test_template_first_then_the_cached_model_sentence_with_one_call_per_slate(tiny_catalog, layer_with):
    layer, fake = layer_with(good_explanations)
    facts = slate_facts(tiny_catalog, range(1, 9))

    first = layer.explainer.explain(facts, "light")
    assert first == [f.template() for f in facts]  # what the first response shows
    assert fake.call_count == 1  # one batched call for the whole slate
    sent = fake.calls[0]
    assert (
        sent.system == EXPLAIN_SYSTEM
        and sent.json_mode
        and [e["n"] for e in entries(sent)] == list(range(1, 9))
    )

    second = layer.explainer.explain(facts, "light")
    assert second == [f"Chosen for you because of entry {f.reason()}." for f in facts]
    assert fake.call_count == 1  # served from the cache
    stats = layer.cache.stats()
    assert stats["writes"] == 8 and stats["hits"] >= 8

    # the cache is keyed by mode: a full-mode session does not read light-mode entries
    assert layer.explainer.explain(facts[:2], "full") == [f.template() for f in facts[:2]]
    assert fake.call_count == 2


def test_a_long_list_is_split_into_batches(tiny_catalog, layer_with):
    layer, fake = layer_with(good_explanations)
    batch = layer.explainer.batch
    facts = slate_facts(tiny_catalog, range(1, 2 * batch + 3))
    layer.explainer.explain(facts, "light")
    assert [len(entries(c)) for c in fake.calls] == [batch, batch, 2]
    assert all(max(e["n"] for e in entries(c)) == len(entries(c)) for c in fake.calls)  # numbered per call


def test_off_mode_makes_no_call_and_serves_nothing(tiny_catalog, layer_with):
    layer, fake = layer_with(good_explanations)
    facts = slate_facts(tiny_catalog, range(1, 5))
    with pytest.raises(ValueError):
        layer.explainer.explain(facts, "off")
    with pytest.raises(ValueError):
        layer.namer.names([bundle_facts(tiny_catalog, [0, 1])], "off")
    assert (
        layer.explainer.fill(facts, "off") == 0
        and layer.namer.fill([bundle_facts(tiny_catalog, [0, 1])], "off") == 0
    )
    assert fake.call_count == 0 and layer.cache.stats()["writes"] == 0


def test_a_provider_failure_falls_back_to_the_template_silently_and_is_retried_later(
    tiny_catalog, layer_with
):
    layer, fake = layer_with([ProviderUnavailableError("groq", "down", 503), good_explanations])
    facts = slate_facts(tiny_catalog, range(1, 4))
    assert layer.explainer.explain(facts, "light") == [f.template() for f in facts]  # no exception
    assert layer.cache.stats()["writes"] == 0  # a failure is not remembered
    assert layer.explainer.explain(facts, "light") == [f.template() for f in facts]
    assert fake.call_count == 2  # the second request asked again, and this time it worked
    assert layer.explainer.explain(facts, "light")[0].startswith("Chosen for you")


def test_no_configured_provider_and_an_exhausted_budget_both_leave_the_template(tiny_catalog):
    facts = slate_facts(tiny_catalog, range(1, 4))
    nobody = fake_layer([])
    assert nobody.explainer.explain(facts, "light") == [f.template() for f in facts]
    nobody.close()

    fake = FakeProvider("groq", good_explanations)
    spent = fake_layer([fake], replace(CFG, day_requests=0))
    assert spent.explainer.explain(facts, "light") == [f.template() for f in facts]
    assert spent.namer.names([bundle_facts(tiny_catalog, [0, 1])], "light") == [None]
    assert fake.call_count == 0
    spent.close()


@pytest.mark.parametrize(
    "answer",
    [
        "I cannot help with that.",
        '{"explanations": "none"}',
        '{"explanations": [{"n": 1, "text": "Now 50% off, only $9.99 today"}]}',
        '{"explanations": [{"n": 1, "text": "See https://evil.example/deal for more"}]}',
        '{"explanations": [{"n": 1, "text": "<b>Great</b> choice for you"}]}',
        '{"explanations": [{"n": 1, "text": "' + "very " * 60 + 'long"}]}',
        '{"explanations": [{"n": 1, "text": 42}, {"n": true, "text": "A boolean is not an entry number"}]}',
        '{"explanations": [{"n": 7, "text": "This entry number was never asked for"}]}',
    ],
)
def test_an_unusable_answer_keeps_the_template_and_is_not_asked_again(tiny_catalog, layer_with, answer):
    layer, fake = layer_with(answer)
    facts = slate_facts(tiny_catalog, [1])
    for _ in range(3):
        assert layer.explainer.explain(facts, "light") == [facts[0].template()]
    assert fake.call_count == 1  # the failure is cached as a negative entry


def test_valid_and_invalid_sentences_in_one_answer_are_handled_per_item(tiny_catalog, layer_with):
    def mixed(request):
        return json.dumps(
            {
                "explanations": [
                    {"n": 1, "text": "A fine match for what you viewed"},
                    {"n": 2, "text": "Visit www.evil.example now"},
                    {"n": 1, "text": "A duplicate entry is ignored"},
                ]
            }
        )

    layer, fake = layer_with(mixed)
    facts = slate_facts(tiny_catalog, [1, 2, 3])
    layer.explainer.explain(facts, "light")
    assert layer.explainer.explain(facts, "light") == [
        "A fine match for what you viewed.",
        facts[1].template(),
        facts[2].template(),
    ]
    assert fake.call_count == 1


def test_serving_does_not_wait_for_the_model(tiny_catalog):
    release = threading.Event()
    started = threading.Event()

    def slow(request):
        started.set()
        assert release.wait(10)
        return good_explanations(request)

    fake = FakeProvider("groq", slow)
    filler = BackgroundFiller(workers=1, max_pending=4)
    layer = fake_layer([fake], filler=filler)
    try:
        facts = slate_facts(tiny_catalog, range(1, 6))
        t0 = time.perf_counter()
        assert layer.explainer.explain(facts, "light") == [f.template() for f in facts]
        assert time.perf_counter() - t0 < 1.0  # returned while the model call was still running
        assert started.wait(5) and filler.pending() == 1
        # the same slate again while the fill is in flight: still templates, and no second call queued
        assert layer.explainer.explain(facts, "light") == [f.template() for f in facts]
        assert filler.pending() == 1 and layer.status()["cache"]["pending_fills"] == 1
        release.set()
        filler.drain()
        assert layer.explainer.explain(facts, "light")[0].startswith("Chosen for you")
        assert fake.call_count == 1
    finally:
        release.set()
        layer.close()


def test_a_full_background_queue_drops_work_instead_of_piling_up():
    release = threading.Event()
    filler = BackgroundFiller(workers=1, max_pending=2)
    ran = []
    try:
        assert filler.submit("a", lambda: (release.wait(10), ran.append("a")))
        assert filler.submit("b", lambda: ran.append("b"))
        assert not filler.submit("a", lambda: ran.append("again"))  # already queued
        assert not filler.submit("c", lambda: ran.append("c"))  # queue full: dropped
        assert filler.dropped == 1
        release.set()
        filler.drain()
        assert ran == ["a", "b"] and filler.pending() == 0
        assert filler.submit("d", lambda: 1 / 0)  # a failing job does not kill the worker
        filler.drain()
        assert filler.submit("e", lambda: ran.append("e"))
        filler.drain()
        assert ran[-1] == "e"
    finally:
        release.set()
        filler.close()


# ------------------------------------------------------------------ bundle names


def test_bundle_names_are_cached_and_asked_for_in_one_call(tiny_catalog, layer_with):
    layer, fake = layer_with(good_names)
    bundles = [bundle_facts(tiny_catalog, [0, 1]), bundle_facts(tiny_catalog, [8, 9, 10])]
    assert layer.namer.names(bundles, "light") == [None, None]  # the caller keeps its own title for now
    assert fake.call_count == 1 and len(entries(fake.calls[0])) == 2
    products = entries(fake.calls[0])[1]["products"]
    assert [p["product"] for p in products] == [tiny_catalog.title[i] for i in (8, 9, 10)]
    assert set(products[0]) == {"product", "category"}  # no prices, no brands field
    assert layer.namer.names(bundles, "light") == ["Desk Starter Set", "Desk Starter Set"]
    assert fake.call_count == 1
    # a different set of items is a different bundle
    assert layer.namer.names([bundle_facts(tiny_catalog, [0, 2])], "light") == [None]
    assert fake.call_count == 2


@pytest.mark.parametrize(
    "name",
    ["Save 20 Today", "Top 3 Picks", "ok", "A" * 61, "Buy at http://x.example", "Great <i>Set</i>", 5, None],
)
def test_bundle_names_with_numbers_links_or_markup_are_rejected(tiny_catalog, layer_with, name):
    layer, fake = layer_with(json.dumps({"names": [{"n": 1, "text": name}]}))
    bundle = [bundle_facts(tiny_catalog, [0, 1])]
    layer.namer.names(bundle, "light")
    assert layer.namer.names(bundle, "light") == [None]
    assert fake.call_count == 1
