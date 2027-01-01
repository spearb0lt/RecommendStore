"""Catalog, engine and bundles on the synthetic dataset."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from reco.explore.sampler import slate_log_prob
from reco.serving.bundles import bundles_from_slate, price_bundle, split_discount
from reco.serving.catalog import Filters, tokenize
from reco.serving.engine import RecContext, stable_seed
from reco.serving.policy import SURFACES, load_policies, parse_policies

# ------------------------------------------------------------------ catalog


def test_card_has_every_field_the_tile_needs(tiny_catalog):
    card = tiny_catalog.card(7)
    assert set(card) == {
        "id", "title", "brand", "dept", "dept_name", "category_id", "category_path", "price", "rating_avg",
        "rating_count", "image", "is_new",
    }  # fmt: skip
    assert card["id"] == 7 and card["dept_name"] in ("Electronics", "Home & Kitchen", "Toys & Games")
    assert len(card["category_path"]) == 3


def test_filters_and_facets_agree(tiny_catalog):
    cat = tiny_catalog
    f = Filters(dept="home", min_price=10, max_price=40)
    m = cat.mask(f)
    assert m.any()
    assert all(cat.card(i)["dept"] == "home" and 10 <= cat.price[i] <= 40 for i in np.flatnonzero(m))
    facets = cat.facets(f)
    # the department facet ignores the department filter, so its counts cover all departments
    assert {d["value"] for d in facets["departments"]} == {"electronics", "home", "toys"}
    assert next(d["count"] for d in facets["departments"] if d["value"] == "home") == int(m.sum())
    assert sum(b["count"] for b in facets["brands"]) == int(m.sum())
    # the price facet ignores the price filter
    home = cat.mask(Filters(dept="home"))
    assert facets["price_min"] <= cat.price[home].min() and facets["price_max"] >= cat.price[home].max()


def test_category_filter_works_at_every_level(tiny_catalog):
    cat = tiny_catalog
    assert cat.category_mask(0).sum() == (cat.dept_idx == cat.depts.index("electronics")).sum()
    assert cat.category_mask(10).sum() == 40
    assert cat.category_mask(100).sum() == 4
    assert cat.category_mask(99999).sum() == 0
    tree = cat.category_tree()
    assert [n["level"] for n in tree] == [0, 0, 0]
    assert sum(n["item_count"] for n in tree) == cat.n_items
    assert all(sum(c["item_count"] for c in n["children"]) == n["item_count"] for n in tree)


def test_sorting_is_total_and_stable(tiny_catalog):
    cat = tiny_catalog
    ids = np.arange(cat.n_items)
    asc = cat.sort_ids(ids, "price_asc")
    assert np.all(np.diff(cat.price[asc]) >= 0)
    desc = cat.sort_ids(ids, "price_desc")
    assert np.all(np.diff(cat.price[desc]) <= 0)
    assert sorted(asc.tolist()) == ids.tolist()
    assert cat.sort_ids(ids, "popular")[0] == int(np.argmax(cat.n_train))


def test_search_ranks_full_matches_first_and_corrects_typos(tiny_catalog):
    cat = tiny_catalog
    res = cat.search("wireless speaker")
    assert len(res.ids) > 0
    assert all({"wireless", "speaker"} <= set(tokenize(cat.title[int(i)])) for i in res.ids)
    typo = cat.search("wirelss speakr")
    assert typo.corrected_query == "wireless speaker"
    assert typo.ids.tolist() == res.ids.tolist()
    assert len(cat.search("zzzzqqq").ids) == 0
    # no item is both: the search relaxes to items matching either word instead of returning nothing
    assert len(cat.search("wireless kettle").ids) > 0
    assert len(cat.search("   ").ids) == 0
    only_home = cat.search("kettle", base=cat.mask(Filters(dept="home")))
    assert all(cat.card(int(i))["dept"] == "home" for i in only_home.ids)
    brand = cat.search("acme")
    assert all(cat.brand[int(i)] == "Acme" for i in brand.ids)


def test_suggest_mixes_kinds_and_points_at_real_items(tiny_catalog):
    out = tiny_catalog.suggest("ket")
    kinds = {s["kind"] for s in out}
    assert "item" in kinds and "query" in kinds
    assert all("kettle" in s["text"] for s in out if s["kind"] == "item")
    assert all(s["item"] is None or tiny_catalog.valid(s["item"]["id"]) for s in out)
    assert tiny_catalog.suggest("k") == []


# ------------------------------------------------------------------ policies


def test_policy_file_is_valid_and_covers_every_surface():
    book = load_policies()
    for surface in SURFACES:
        assert book.get(book.default_for(surface)) is not None


def test_profiles_override_surface_defaults():
    doc = {
        "policies": {
            "a": {"retrievers": ["popular"], "fallback": None},
            "b": {"retrievers": ["trending"], "fallback": None},
        },
        "surfaces": dict.fromkeys(SURFACES, "a"),
        "profiles": {"live": {"surfaces": {"home_for_you": "b"}}},
    }
    assert parse_policies(doc).default_for("home_for_you") == "a"
    assert parse_policies(doc, "local").default_for("home_for_you") == "a"  # no such profile: the base
    live = parse_policies(doc, "live")
    assert live.default_for("home_for_you") == "b" and live.default_for("home_trending") == "a"
    # a profile that is not the one asked for is still checked
    with pytest.raises(ValueError, match=r"profile live.*unknown policy"):
        parse_policies({**doc, "profiles": {"live": {"surfaces": {"home_for_you": "zzz"}}}}, "local")
    with pytest.raises(ValueError, match=r"profile live.*unknown surface"):
        parse_policies({**doc, "profiles": {"live": {"surfaces": {"nope": "a"}}}})


def test_a_profile_publishes_only_the_models_it_lists(tiny_catalog, tiny_models):
    from reco.serving.engine import Engine, ModelStore

    doc = {
        "policies": {
            "a": {"retrievers": ["popular", "rp3beta"], "fallback": None},
            "b": {"retrievers": ["trending"], "fallback": None},
        },
        "surfaces": dict.fromkeys(SURFACES, "a"),
        "profiles": {"small": {"models": ["popular", "trending"]}},
    }
    assert parse_policies(doc).published is None and parse_policies(doc, "local").published is None
    book = parse_policies(doc, "small")
    assert book.published == frozenset({"popular", "trending"})
    with pytest.raises(ValueError, match="list of model names"):
        parse_policies({**doc, "profiles": {"small": {"models": "popular"}}})

    # the artifact of rp3beta is on the disk, but this deployment does not publish it
    for name, model in tiny_models.loaded().items():
        model.save(tiny_models.root / name)
    store = ModelStore(root=tiny_models.root, only=book.published)
    assert store.has("popular") and not store.has("rp3beta") and store.get("rp3beta") is None
    engine = Engine(tiny_catalog, book, store)
    assert engine.missing_models("a") == ["rp3beta"]
    slate = engine.recommend(RecContext(surface="home_for_you", history=[1, 2, 3], seed=2))
    assert slate.items and any("without rp3beta" in n for n in slate.notes)
    assert sorted(store.loaded()) == ["popular"]
    assert ModelStore(root=tiny_models.root).has("rp3beta")  # without a list, what is saved may load


def test_item_vectors_are_read_only_for_rerankers_that_compare_items(tiny_engine, monkeypatch):
    from reco.rerank.diversity import USES_VECTORS

    assert frozenset({"mmr", "dpp"}) == USES_VECTORS
    asked: list[int] = []
    real = type(tiny_engine)._item_vectors
    monkeypatch.setattr(type(tiny_engine), "_item_vectors", lambda self: asked.append(1) or real(self))
    ctx = RecContext(surface="home_for_you", history=[1, 2, 3], seed=4)
    tiny_engine.recommend(ctx)  # for_you: diversity by category and brand
    tiny_engine.recommend(dataclasses.replace(ctx, policy_id="for_you_calibrated"))
    assert asked == []
    tiny_engine.recommend(dataclasses.replace(ctx, policy_id="for_you_mmr"))
    tiny_engine.recommend(dataclasses.replace(ctx, policy_id="for_you_dpp"))
    assert asked == [1, 1]


def test_a_profile_refuses_definitions_that_need_models_it_withholds():
    """Experiments, bandits and rollouts are written for the full model set. Under a profile that
    publishes fewer models, an arm that needs a withheld one would be served by something else than
    its name says, so such a definition must not run there."""
    full, live = load_policies(), load_policies(profile="live")
    assert full.withheld("for_you") == () and full.not_routable(["for_you", "sasrec"]) is None
    # the full pipeline needs the neural retrievers and the full ranker; the live profile has neither
    missing = live.withheld("for_you")
    assert missing and set(missing) <= set(live.get("for_you").models) and not set(missing) & live.published
    why = live.not_routable(["popular", "for_you"], ["home_for_you"])
    assert why is not None and "for_you" in why and "does not publish" in why
    # what the profile publishes in full may be routed to, alone or together
    assert live.withheld("rp3beta") == () and live.withheld("for_you_compact") == ()
    assert live.not_routable(["rp3beta", "itemknn", "popular", "for_you_compact"], ["pdp_similar"]) is None
    # a surface's own default under the profile is the profile's decision, even when it runs degraded;
    # the same policy on another surface is not
    degraded = [s for s in SURFACES if live.withheld(live.default_for(s))]
    assert degraded, "the shipped live profile keeps at least one default that runs without a model"
    surface = degraded[0]
    policy = live.default_for(surface)
    assert live.not_routable([policy], [surface]) is None
    other = next(s for s in SURFACES if live.default_for(s) != policy)
    assert live.not_routable([policy], [other]) is not None
    assert live.withheld("no-such-policy") == ()  # unknown ids are another check's business


def test_shipped_profiles_point_at_policies_that_exist():
    local, live = load_policies(profile="local"), load_policies(profile="live")
    assert set(local.policies) == set(live.policies)
    for surface in SURFACES:
        assert live.default_for(surface) in live.policies
    # a ranked policy lists exactly its ranker's sources: checked against the saved ranker elsewhere,
    # and here that no ranked default falls back to a policy that needs the same ranker
    for book in (local, live):
        for surface in SURFACES:
            spec = book.get(book.default_for(surface))
            if spec.ranker:
                assert spec.fallback and not book.get(spec.fallback).ranker
    # the live profile serves the compact pipeline and publishes everything that pipeline needs,
    # and nothing neural
    assert local.published is None and live.published is not None
    assert live.default_for("home_for_you") == "for_you_compact" != local.default_for("home_for_you")
    assert set(live.get("for_you_compact").models) <= live.published
    assert not live.published & {
        "sasrec",
        "gru4rec",
        "twotower",
        "multvae",
        "lightgcn",
        "bpr",
        "text_emb",
        "ltr",
    }
    for surface in SURFACES:  # every live default can serve from the published set alone
        spec = live.get(live.default_for(surface))
        assert any(r.model in live.published for r in spec.retrievers), surface


def test_policy_parser_rejects_bad_configs():
    good = {"policies": {p: {"retrievers": ["popular"], "fallback": None} for p in
                         ("for_you", "similar", "trending", "new_noteworthy", "complements", "next_item")}}  # fmt: skip
    parse_policies(good)
    with pytest.raises(ValueError):
        parse_policies({**good, "surfaces": {"nope": "for_you"}})
    with pytest.raises(ValueError):
        parse_policies({**good, "surfaces": {"home_for_you": "missing"}})
    with pytest.raises(ValueError):
        parse_policies({"policies": {**good["policies"], "x": {"retrievers": []}}})
    with pytest.raises(ValueError):  # a deterministic policy is refused at load time
        parse_policies(
            {
                "policies": {
                    **good["policies"],
                    "x": {"retrievers": ["popular"], "exploration": {"epsilon": 0}},
                }
            }
        )


# ------------------------------------------------------------------ engine


def _history(tiny_ds, user: int) -> list[int]:
    from reco.data.store import VAL

    return tiny_ds.histories(VAL).of(user).tolist()


def test_slate_is_unique_respects_exclusions_and_logs_auditable_propensities(tiny_engine, tiny_ds):
    hist = _history(tiny_ds, 3)
    ctx = RecContext(
        surface="home_for_you", history=hist, cart=[hist[0]], exclude={5, 6}, seed=11, trace=True
    )
    slate = tiny_engine.recommend(ctx)
    assert len(slate.items) == 12 == len(set(slate.items))
    assert not set(slate.items) & (set(hist) | {5, 6})
    assert slate.policy.id == "for_you"
    # audit: recompute the slate's probability from what was logged
    pos = {i: j for j, i in enumerate(slate.pool_ids)}
    order = np.array([pos[i] for i in slate.items])
    logp = slate_log_prob(np.array(slate.pool_scores), order, slate.explore)
    assert logp == pytest.approx(float(np.log(slate.propensities).sum()), rel=1e-9)
    assert all(0 < p <= 1 for p in slate.propensities)
    # trace: one per item, ending with the exploration stage that carries the propensity
    assert len(slate.traces) == 12
    for trace, p in zip(slate.traces, slate.propensities, strict=True):
        assert trace["stages"][-1]["stage"] == "explore" and trace["propensity"] == p
        assert any(s["stage"] == "retrieval" for s in trace["stages"])


def test_same_seed_gives_the_same_slate_and_different_seeds_explore(tiny_engine, tiny_ds):
    hist = _history(tiny_ds, 9)
    a = tiny_engine.recommend(RecContext(surface="home_for_you", history=hist, seed=5))
    b = tiny_engine.recommend(RecContext(surface="home_for_you", history=hist, seed=5))
    assert a.items == b.items and a.propensities == b.propensities and a.request_id != b.request_id
    seen = {
        tuple(tiny_engine.recommend(RecContext(surface="home_for_you", history=hist, seed=s)).items)
        for s in range(12)
    }
    assert len(seen) > 1
    assert a.traces is None


def test_personalised_slate_reflects_the_shopper_taste_group(tiny_engine, tiny_ds):
    user = 4  # taste group 4 prefers items 160..199
    slate = tiny_engine.recommend(RecContext(surface="home_for_you", history=_history(tiny_ds, user), seed=1))
    in_group = sum(160 <= i < 200 for i in slate.items)
    assert in_group >= 8


def test_no_history_falls_back_and_seeded_rails_hide(tiny_engine, tiny_ds):
    slate = tiny_engine.recommend(RecContext(surface="home_for_you", seed=1))
    assert len(slate.items) == 12 and not slate.fallback_used  # its own trending retriever still answers
    knn = tiny_engine.recommend(RecContext(surface="home_for_you", policy_id="itemknn", seed=1, trace=True))
    assert len(knn.items) == 12 and knn.fallback_used  # a history-only model has nothing to say
    assert all(any(s["note"] and "fallback" in s["note"] for s in t["stages"]) for t in knn.traces)
    # the flag is about the slate, not the pool behind it: a policy that fills its slate and only
    # needs the fallback to fill the larger pool the exploration layer draws from is not "on fallback"
    warm = tiny_engine.recommend(
        RecContext(
            surface="home_for_you", policy_id="itemknn", history=_history(tiny_ds, 4), seed=1, trace=True
        )
    )
    assert len(warm.items) == 12 and not warm.fallback_used
    for surface in (
        "pdp_similar",
        "home_because_viewed",
        "cart_complete",
        "wishlist_more",
        "wishlist_cheaper",
        "order_next",
    ):
        hidden = tiny_engine.recommend(RecContext(surface=surface))
        # hidden by design, which the empty-slate alert must not take for a failure
        assert hidden.items == [] and hidden.empty_reason == "not_applicable"
    filler = tiny_engine.recommend(RecContext(surface="cart_shipping_filler", cart=[1], shipping_gap=0.0))
    assert filler.items == [] and filler.empty_reason == "not_applicable"
    assert slate.empty_reason is None  # a slate with items has no reason to be empty


def test_cheaper_alternatives_are_the_same_type_and_clearly_cheaper(tiny_engine):
    cat = tiny_engine.catalog

    def cheaper_than(i: int) -> np.ndarray:
        return (cat.cat == cat.cat[i]) & (cat.price > 0) & (cat.price <= cat.price[i] * 0.9)

    saved = next(i for i in range(cat.n_items) if cheaper_than(i).sum() >= 3)
    slate = tiny_engine.recommend(RecContext(surface="wishlist_cheaper", wishlist=[saved], seed=3))
    assert slate.items and saved not in slate.items
    assert all(cheaper_than(saved)[i] for i in slate.items)
    assert len(slate.items) == min(
        12, int(cheaper_than(saved).sum())
    )  # the fallback fills from the same pool

    # two saved items: each alternative undercuts at least one of them, within that item's own type
    other = next(i for i in range(cat.n_items) if cat.cat[i] != cat.cat[saved] and cheaper_than(i).sum() >= 1)
    both = tiny_engine.recommend(RecContext(surface="wishlist_cheaper", wishlist=[saved, other], seed=3))
    assert all(cheaper_than(saved)[i] or cheaper_than(other)[i] for i in both.items)

    # the cheapest item of its type has no cheaper alternative, so the rail hides
    same = np.flatnonzero(cat.cat == cat.cat[saved])
    lowest = int(same[np.argmin(cat.price[same])])
    assert tiny_engine.recommend(RecContext(surface="wishlist_cheaper", wishlist=[lowest])).items == []


def _order(slate) -> np.ndarray:
    """Positions in the pool of the items a slate shows, in slate order."""
    at = {i: n for n, i in enumerate(slate.pool_ids)}
    return np.array([at[i] for i in slate.items], dtype=np.int64)


def test_surface_scopes(tiny_engine, tiny_catalog):
    cat = tiny_catalog
    anchor = 42
    similar = tiny_engine.recommend(RecContext(surface="pdp_similar", anchor_item=anchor, seed=1))
    assert similar.items and anchor not in similar.items
    assert all(cat.cat_l1[i] == cat.cat_l1[anchor] for i in similar.items)

    # substitutes: the anchor's own product type leads, even the items no neighbour model returned;
    # the type is too small to fill the rail (3 other items), so its category supplies the rest
    own = [i for i in range(cat.n_items) if cat.cat[i] == cat.cat[anchor] and i != anchor]
    assert len(own) == 3 and set(similar.pool_ids[:3]) == set(own)
    assert all(cat.cat[i] != cat.cat[anchor] for i in similar.pool_ids[3:])
    assert similar.pool_scores == sorted(similar.pool_scores, reverse=True)
    assert len(set(similar.pool_ids)) == len(similar.pool_ids)
    assert np.isclose(slate_log_prob(np.array(similar.pool_scores), _order(similar), similar.explore),
                      float(np.log(similar.propensities).sum()))  # fmt: skip
    # a type that can fill the rail on its own is the whole pool
    few = tiny_engine.recommend(RecContext(surface="pdp_similar", anchor_item=anchor, seed=1, k=2))
    assert len(few.items) == 2 and set(few.pool_ids) <= set(own)
    traced = tiny_engine.recommend(RecContext(surface="pdp_similar", anchor_item=anchor, seed=1, trace=True))
    assert any(st["name"] == "same_type_first" for tr in traced.traces for st in tr["stages"])

    goes = tiny_engine.recommend(RecContext(surface="atc_goes_with", anchor_item=anchor, seed=1))
    assert goes.items and all(cat.cat[i] != cat.cat[anchor] for i in goes.items)

    new = tiny_engine.recommend(RecContext(surface="home_new", seed=1))
    assert all(cat.is_new[i] for i in new.items)

    gap = 12.0
    filler = tiny_engine.recommend(
        RecContext(surface="cart_shipping_filler", cart=[anchor], shipping_gap=gap, seed=1)
    )
    assert filler.items and all(gap <= cat.price[i] <= max(gap * 1.6, gap + 8) for i in filler.items)

    cheap = tiny_engine.recommend(RecContext(surface="checkout_addons", cart=[anchor], seed=1))
    assert cheap.items and all(cat.price[i] <= 15.0 for i in cheap.items)


def test_a_product_in_a_tiny_category_gets_its_similar_rail_from_the_department(tiny_catalog, tiny_models):
    """The source has promotional category nodes with a handful of products, or one. Their rail
    was short or empty under every policy; the pool now widens to the department, closest first."""
    from reco.serving.engine import Engine

    cat = tiny_catalog
    anchor = 42
    same_type, other_type = [i for i in range(cat.n_items) if cat.cat[i] == cat.cat[anchor] and i != anchor][
        :2
    ]
    leaf, l1 = cat.cat.copy(), cat.cat_l1.copy()
    node, its_type, its_other_type = int(l1.max()) + 1000, int(leaf.max()) + 1000, int(leaf.max()) + 1001
    l1[[anchor, same_type, other_type]] = node  # a node of three products, of two types
    leaf[[anchor, same_type]] = its_type
    leaf[other_type] = its_other_type
    small = dataclasses.replace(cat, cat=leaf, cat_l1=l1)
    engine = Engine(small, load_policies(), tiny_models)

    for policy in ("similar", "similar_blend", "rp3beta"):
        slate = engine.recommend(
            RecContext(surface="pdp_similar", anchor_item=anchor, seed=1, policy_id=policy)
        )
        assert len(slate.items) == 12 and anchor not in slate.pool_ids, policy
        assert all(small.dept_idx[i] == small.dept_idx[anchor] for i in slate.pool_ids), policy
        # the product of the same type leads, then the other product of the node, then the department
        assert slate.pool_ids[:2] == [same_type, other_type], policy
        assert slate.pool_scores == sorted(slate.pool_scores, reverse=True)
        assert np.isclose(slate_log_prob(np.array(slate.pool_scores), _order(slate), slate.explore),
                          float(np.log(slate.propensities).sum()))  # fmt: skip

    # a product alone in its node: the rail is no longer empty
    l1[[same_type, other_type]] = cat.cat_l1[[same_type, other_type]]
    leaf[[same_type, other_type]] = cat.cat[[same_type, other_type]]
    alone = Engine(dataclasses.replace(cat, cat=leaf, cat_l1=l1), load_policies(), tiny_models)
    slate = alone.recommend(RecContext(surface="pdp_similar", anchor_item=anchor, seed=1))
    assert len(slate.items) == 12 and all(cat.dept_idx[i] == cat.dept_idx[anchor] for i in slate.items)

    # a category that can fill the rail is untouched: nothing from outside it
    usual = Engine(cat, load_policies(), tiny_models).recommend(
        RecContext(surface="pdp_similar", anchor_item=anchor, seed=1)
    )
    assert all(cat.cat_l1[i] == cat.cat_l1[anchor] for i in usual.pool_ids)


def test_products_of_the_type_that_no_model_returned_still_reach_the_similar_rail(tiny_catalog, tmp_path):
    """A type large enough to be the whole pool, of which the policy's model knows three products
    (nobody has interacted with the others): the rest of the type is added and the rail is full.
    Before, the pool kept the size the model gave it and the rail came back with three."""
    from reco.models.base import Recommender
    from reco.serving.engine import Engine, ModelStore
    from reco.serving.policy import PolicyBook, PolicySpec, RetrieverSpec

    cat = tiny_catalog
    anchor = 42
    category = [i for i in range(cat.n_items) if cat.cat_l1[i] == cat.cat_l1[anchor] and i != anchor]
    kind = category[::3]  # thirteen products become one product type with the anchor
    assert len(kind) == 13
    leaf = cat.cat.copy()
    leaf[[anchor, *kind]] = int(leaf.max()) + 1000

    class Few(Recommender):
        """Knows three neighbours; scores 0, "no evidence", for everything else."""

        name = "few"
        family = "item-item"

        def fit(self, ds, upto=0):
            self.n_items = cat.n_items
            return self

        def score(self, batch):
            out = np.zeros((len(batch), cat.n_items), dtype=np.float32)
            out[:, kind[:3]] = [3.0, 2.0, 1.0]
            return out

        def _save(self, path): ...

        def _load(self, path): ...

    store = ModelStore(root=tmp_path)
    store.put("few", Few().fit(None))
    few = PolicySpec(
        id="few", name="Few", family="test", description="", retrievers=(RetrieverSpec(model="few"),)
    )
    book = load_policies()
    engine = Engine(
        dataclasses.replace(cat, cat=leaf), PolicyBook({**book.policies, "few": few}, book.defaults), store
    )
    slate = engine.recommend(
        RecContext(surface="pdp_similar", anchor_item=anchor, seed=1, policy_id="few", trace=True)
    )
    assert slate.policy.id == "few" and len(slate.items) == 12
    assert slate.pool_ids[:3] == kind[:3] and set(slate.pool_ids) == set(kind)
    added = [tr for tr in slate.traces if any(st["name"] == "same product type" for st in tr["stages"])]
    assert len(added) >= 9  # at least nine of the twelve shown came from the type, not from the model
    assert np.isclose(slate_log_prob(np.array(slate.pool_scores), _order(slate), slate.explore),
                      float(np.log(slate.propensities).sum()))  # fmt: skip


def test_complement_surface_recovers_the_planted_pair(tiny_engine):
    # items (2n, 2n+1) are always bought together and sit on sibling shelves
    lead = 0
    anywhere = 0
    for seed in range(40):
        slate = tiny_engine.recommend(RecContext(surface="atc_goes_with", anchor_item=80, seed=seed))
        lead += int(slate.items[0] == 81)
        anywhere += int(81 in slate.items)
    assert anywhere >= 36  # nearly always in the four slots
    assert 12 <= lead <= 36  # usually first, but exploration moves it sometimes


def test_lab_override_and_unavailable_policy(tiny_engine):
    over = tiny_engine.recommend(RecContext(surface="home_trending", policy_id="popular", seed=1))
    assert over.policy.id == "popular"
    missing = tiny_engine.recommend(
        RecContext(surface="home_for_you", history=[1, 2], policy_id="als", seed=1)
    )
    assert missing.requested_policy == "als" and missing.policy.id != "als" and missing.items
    assert any("not available" in n for n in missing.notes)
    unknown = tiny_engine.recommend(RecContext(surface="home_trending", policy_id="does-not-exist", seed=1))
    assert unknown.policy.id == "trending"
    assert tiny_engine.available("als") is False  # this fixture does not fit ALS
    assert tiny_engine.available("similar") is True
    # a pipeline with one model missing still serves, and says what it is running without
    assert tiny_engine.available("for_you_lite") is True
    assert tiny_engine.missing_models("for_you_lite") == ["als"]
    degraded = tiny_engine.recommend(
        RecContext(surface="home_for_you", history=[1, 2], policy_id="for_you_lite", seed=1)
    )
    assert degraded.policy.id == "for_you_lite" and any("without als" in n for n in degraded.notes)
    # the full pipeline without its neural retrievers and its ranker: the merged order of what is there
    assert "ltr" in tiny_engine.missing_models("for_you") and "sasrec" in tiny_engine.missing_models(
        "for_you"
    )
    full = tiny_engine.recommend(RecContext(surface="home_for_you", history=[1, 2], seed=1))
    assert (
        full.policy.id == "for_you" and full.items and any("without" in n and "ltr" in n for n in full.notes)
    )


def test_reward_presets_move_the_slate_in_the_stated_direction(tiny_engine, tiny_ds, tiny_catalog):
    hist = _history(tiny_ds, 2)

    def mean_of(preset, attr):
        vals = []
        for seed in range(30):
            s = tiny_engine.recommend(
                RecContext(
                    surface="home_for_you", history=hist, reward_preset=preset, seed=seed, policy_id="rp3beta"
                )
            )
            vals.append(float(getattr(tiny_catalog, attr)[s.items].mean()))
        return float(np.mean(vals))

    assert mean_of("revenue", "price") > mean_of("engagement", "price")
    assert mean_of("discovery", "popularity") < mean_of("engagement", "popularity")


def test_listing_order_is_a_stable_permutation(tiny_engine, tiny_catalog, tiny_ds):
    cand = np.flatnonzero(tiny_catalog.mask(Filters(dept="home")))
    cand = tiny_catalog.sort_ids(cand, "popular")
    seed = stable_seed("visitor", "2026-01-01", "home")
    ctx = RecContext(surface="listing_recommended", history=_history(tiny_ds, 1), candidates=cand, seed=seed)
    slate, order, head = tiny_engine.order_listing(ctx, head=24)
    assert sorted(order.tolist()) == sorted(cand.tolist())
    assert head == 24 and order[:head].tolist() == slate.items
    _, again, _ = tiny_engine.order_listing(ctx, head=24)
    assert again.tolist() == order.tolist()
    assert stable_seed("a", 1) == stable_seed("a", 1) != stable_seed("a", 2)


def test_search_rerank_keeps_every_hit_and_text_relevance_leads(tiny_engine, tiny_catalog, tiny_ds):
    res = tiny_catalog.search("speaker")
    ctx = RecContext(
        surface="search_rerank",
        history=_history(tiny_ds, 0),
        candidates=res.ids,
        candidate_prior=res.scores,
        seed=3,
    )
    slate, order, _ = tiny_engine.order_listing(ctx, head=10)
    assert sorted(order.tolist()) == sorted(res.ids.tolist())
    assert all("speaker" in tiny_catalog.title[i] for i in slate.items)


def test_model_from_another_catalog_is_refused(tiny_catalog, tiny_models):
    from reco.models import MostPopular
    from reco.serving.engine import Engine, ModelStore

    bad = MostPopular()
    bad.n_items = tiny_catalog.n_items + 1
    bad.vec = np.ones(bad.n_items, dtype=np.float32)
    store = ModelStore(root=tiny_models.root)
    store.put("popular", bad)
    with pytest.raises(ValueError, match="different dataset versions"):
        Engine(tiny_catalog, load_policies(), store)


# ------------------------------------------------------------------ bundles


def test_bundle_prices_add_up_to_the_cent(tiny_catalog):
    offer = price_bundle(tiny_catalog, 10, (11, 50))
    assert offer.discount_pct == 8.0
    assert offer.list_cents == sum(tiny_catalog.price_cents(i) for i in (10, 11, 50))
    assert offer.bundle_cents == round(offer.list_cents * 0.92)
    shares = split_discount(tiny_catalog, offer)
    assert set(shares) == {10, 11, 50} and sum(shares.values()) == offer.savings_cents
    assert all(v >= 0 for v in shares.values())
    assert (
        price_bundle(tiny_catalog, 10, (50, 11)).bundle_id == offer.bundle_id
    )  # order of add-ons is irrelevant
    assert price_bundle(tiny_catalog, 10, (11,)).discount_pct == 5.0


def test_bundles_from_a_product_page_and_from_a_cart(tiny_engine):
    found = 0
    for seed in range(10):
        pdp = tiny_engine.recommend(RecContext(surface="pdp_bundle", anchor_item=42, k=2, seed=seed))
        offers = bundles_from_slate(tiny_engine, pdp, [42])
        assert len(offers) <= 1
        for o in offers:
            assert o.anchor == 42 and o.addons == (43,)  # the only item with co-purchase evidence
            found += 1
    assert found >= 7

    cart = [42, 130]
    seen_anchors = set()
    for seed in range(10):
        slate = tiny_engine.recommend(RecContext(surface="cart_bundles", cart=cart, k=4, seed=seed))
        offers = bundles_from_slate(tiny_engine, slate, cart)
        used = [a for o in offers for a in o.addons]
        assert len(used) == len(set(used)) and set(used) <= set(slate.items)
        for o in offers:
            assert o.anchor in cart and o.addons == (o.anchor + 1,)
            seen_anchors.add(o.anchor)
    assert seen_anchors == {42, 130}
    assert bundles_from_slate(tiny_engine, slate, []) == []


def test_home_bundles_anchor_on_the_latest_items_or_on_popular_ones(tiny_engine):
    cat = tiny_engine.catalog
    seen = set()
    for seed in range(10):
        ctx = RecContext(surface="home_bundles", history=[5, 42, 130, 42], seed=seed)
        slate = tiny_engine.recommend(ctx)
        assert slate.seed_items == [5, 130, 42]  # the latest three distinct items, oldest first
        assert not set(slate.items) & set(slate.seed_items)  # an anchor is never its own add-on
        for o in bundles_from_slate(tiny_engine, slate, slate.seed_items, max_bundles=3):
            assert o.anchor in slate.seed_items
            if o.anchor in (42, 130):
                assert o.addons == (o.anchor + 1,)  # the planted pairs
                seen.add(o.anchor)
    assert seen == {42, 130}

    # recently viewed items come before the wider history
    viewed = tiny_engine.recommend(RecContext(surface="home_bundles", history=[5], viewed=[42], seed=1))
    assert viewed.seed_items == [42]

    # a first-time visitor: the most popular items are the anchors, so the block is not empty-handed
    cold = tiny_engine.recommend(RecContext(surface="home_bundles", seed=1))
    assert len(cold.seed_items) == 6
    assert cat.popularity[cold.seed_items].min() >= np.sort(cat.popularity)[-6]
    assert cold.items and not set(cold.items) & set(cold.seed_items)


def test_a_popularity_slate_never_becomes_a_bundle(tiny_engine):
    """A fallback to a popularity policy is not evidence that two items are bought together."""
    for policy in ("popular", "trending"):
        slate = tiny_engine.recommend(
            RecContext(surface="pdp_bundle", anchor_item=42, k=2, seed=1, policy_id=policy)
        )
        assert slate.items
        assert bundles_from_slate(tiny_engine, slate, [42]) == []


def test_edit_distance_counts_a_swap_as_one_edit():
    from reco.serving.catalog import _edit_distance

    assert _edit_distance("cabel", "cable") == 1
    assert _edit_distance("cable", "cable") == 0
    assert _edit_distance("speakr", "speaker") == 1
    assert _edit_distance("kitten", "sitting") == 3  # capped
    assert _edit_distance("ab", "ba") == 1
    assert _edit_distance("abc", "abcdefg") == 3
