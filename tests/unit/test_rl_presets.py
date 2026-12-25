"""Reward presets, simulated session logs and the per-preset metrics. NumPy only (no torch)."""

from __future__ import annotations

import numpy as np
import pytest

from reco.explore.sampler import ExploreConfig
from reco.rl import preset_eval as pe
from reco.rl import rewards as rw
from reco.rl.sessions import collect_interactions, session_outcomes
from reco.rl.worlds import describe, subset_world
from reco.sim.behavior import RewardSpec
from reco.sim.env import MixedCandidates
from reco.sim.policies import SlatePolicy, category_scorer, uniform_policy
from reco.sim.variants import make_env
from reco.sim.world import World


@pytest.fixture(scope="module")
def world() -> World:
    return World.synthetic(n_items=400, seed=0)


def test_preset_names_match_the_rule_based_presets():
    from reco.rerank.rules import PRESETS as RULE_PRESETS

    assert tuple(RULE_PRESETS) == rw.PRESET_NAMES == tuple(rw.PRESETS)


def test_interaction_rewards_follow_the_plan():
    cart = np.array([0, 1, 1, 0], dtype=bool)
    purchase = np.array([0, 0, 1, 0], dtype=bool)
    price = np.array([10.0, 20.0, 40.0, 5.0])
    novelty = np.array([0.0, 0.5, 1.0, 0.25])
    switched = np.array([0, 1, 0, 1], dtype=bool)

    def r(name, **kw):
        return rw.interaction_reward(rw.PRESETS[name], cart, purchase, price, novelty, switched, 20.0, **kw)

    assert r("engagement").tolist() == [1, 1, 1, 1]
    assert r("conversion").tolist() == [1, 4, 9, 1]  # click 1, cart 3, purchase 5
    assert r("revenue").tolist() == [0, 0, 2, 0]  # price over the reference price, on purchase only
    assert np.allclose(r("discovery"), r("conversion") + 2.0 * novelty)
    parts = sum(w * r(name) for name, w in rw.BALANCED_WEIGHTS.items())
    assert np.allclose(r("balanced"), parts)
    assert np.allclose(
        rw.interaction_reward(rw.balanced({"engagement": 1.0}), cart, purchase, price), r("engagement")
    )
    # the constrained preset is the revenue reward plus lambda times the category switch
    assert np.allclose(r("constrained", lam=0.0), r("revenue"))
    assert np.allclose(r("constrained", lam=0.7), r("revenue") + 0.7 * switched)
    assert rw.PRESETS["constrained"].constrained and not rw.PRESETS["revenue"].constrained
    # the ratio sweep keeps cart at 0.6 of the purchase reward and ratio 5 is the default preset
    swept = rw.conversion(10.0)
    assert (swept.click, swept.cart, swept.purchase) == (1.0, 6.0, 10.0)
    assert rw.conversion(5.0) == rw.PRESETS["conversion"]
    for preset in rw.PRESETS.values():
        assert preset.formula() and preset.expected and preset.description


def test_simulator_reward_specs_agree_with_the_simulator_presets():
    for name in ("engagement", "conversion", "revenue"):
        mine, theirs = rw.PRESETS[name].sim_spec(), RewardSpec.preset(name)
        assert (mine.click, mine.cart, mine.purchase, mine.revenue) == (
            theirs.click,
            theirs.cart,
            theirs.purchase,
            theirs.revenue,
        )


def test_item_novelty_is_zero_for_the_head_and_one_for_the_tail():
    pop = np.array([1000.0, 100.0, 10.0, 1.0])
    nov = rw.item_novelty(pop)
    assert nov[0] == 0.0 and nov[-1] == 1.0
    assert np.all(np.diff(nov) > 0)
    assert np.all(rw.item_novelty(np.full(5, 3.0)) == 0.0)


def test_subset_world_keeps_the_most_popular_items(world):
    small = subset_world(world, 150)
    ids = np.array(small.meta["subset_item_ids"])
    assert small.n_items == 150 and len(ids) == 150
    assert world.item_pop[ids].min() >= np.sort(world.item_pop)[-150]
    assert np.array_equal(small.item_price, world.item_price[ids])
    assert np.array_equal(small.item_vec, world.item_vec[ids])
    assert small.hist_items.max() < 150 and (small.hist_items >= 0).any(axis=1).all()
    assert small.item_cat_l1.max() + 1 == small.n_l1 == len(small.l1_centroid)
    assert small.meta["simulated"] and "150 most popular of 400" in describe(small)
    assert subset_world(world, 10_000) is world
    cand = MixedCandidates(small.public)(small.hist_items[:50], 12, np.random.default_rng(0))
    assert cand.max() < 150


def test_interaction_log_is_a_consistent_click_log(world):
    env = make_env(world, "base", n_users=800, slate_size=4, n_candidates=12, horizon=8)
    policy = SlatePolicy(category_scorer(world.public), ExploreConfig(temperature=3.0, epsilon=0.2), 4)
    log = collect_interactions(env, policy, 2400, seed=3)
    assert log.simulated and len(log) > 300
    assert log.state.shape == (len(log), world.hist_items.shape[1])
    assert not (log.purchase & ~log.cart).any()  # a purchase is always a cart first
    assert (log.state != log.item[:, None]).all()  # the pool never offers an item already in the history
    same = log.session[1:] == log.session[:-1]
    assert np.array_equal(log.next_state()[:-1][same], log.state[1:][same])  # the state grows click by click
    assert np.array_equal(log.last[:-1], ~same) and log.last[-1]
    assert log.n_requests >= 2400
    train, val, test = log.split(seed=0)
    assert len(train) + len(val) + len(test) == len(log)
    assert not set(train.session) & set(test.session) and not set(val.session) & set(test.session)
    assert len(train) > len(val) > 0 and len(test) > 0


def test_next_item_metrics_against_a_scorer_with_a_known_ranking():
    n_items = 50

    def score_fn(states):  # item i gets score -i for everyone: the ranking is 0, 1, 2, ...
        return np.tile(-np.arange(n_items, dtype=np.float32), (len(states), 1))

    states = np.array([[-1, -1, 0], [-1, 1, 2], [-1, -1, -1], [3, 4, 5]])
    targets = np.array([4, 0, 9, 30])
    assert pe.target_ranks(score_fn, states, targets, exclude_seen=False).tolist() == [4, 0, 9, 30]
    # with the history removed from the ranking the first target moves up one place, the last one six... three
    assert pe.target_ranks(score_fn, states, targets, exclude_seen=True).tolist() == [3, 0, 9, 27]
    m = pe.hit_and_ndcg(np.array([0, 4, 9, 30]), ks=(5, 10))
    assert m["hr@5"] == 0.5 and m["hr@10"] == 0.75
    assert m["ndcg@5"] == pytest.approx((1.0 + 1.0 / np.log2(6.0)) / 4)
    lists = pe.top_lists(score_fn, states, k=3)
    assert lists.tolist() == [[1, 2, 3], [0, 3, 4], [0, 1, 2], [0, 1, 2]]


def test_list_metrics_known_answers(world):
    items = world.public
    by_pop = np.argsort(-items.pop, kind="stable")
    head = np.tile(by_pop[:5], (20, 1))  # everyone gets the five most popular items
    m = pe.list_metrics(head, items)
    assert m["coverage"] == pytest.approx(5 / items.n_items)
    assert m["popularity_rank"] == pytest.approx(3.0)  # ranks 1 to 5
    assert m["head_share"] == 1.0
    assert m["price"] == pytest.approx(float(items.price[by_pop[:5]].mean()))
    one_cat = np.flatnonzero(items.cat_l1 == 0)[:5][None, :]
    assert pe.list_metrics(one_cat, items)["diversity"] == 0.0
    spread = np.array([[int(np.flatnonzero(items.cat_l1 == g)[0]) for g in range(5)]])
    assert pe.list_metrics(spread, items)["diversity"] == 1.0
    rng = np.random.default_rng(0)
    wide = np.array([rng.choice(items.n_items, 5, replace=False) for _ in range(400)])
    assert pe.list_metrics(wide, items)["exposure_gini"] < m["exposure_gini"]
    assert pe.list_overlap(head, head) == 1.0 and pe.list_overlap(head, np.tile(by_pop[5:10], (20, 1))) == 0.0


def test_session_outcomes_rank_a_sensible_policy_above_a_random_one(world):
    env = make_env(world, "base", n_users=1500, slate_size=4, n_candidates=12, horizon=8)
    good = session_outcomes(
        env, SlatePolicy(category_scorer(world.public), ExploreConfig(), 4), 6000, 5, world.public
    )
    rand = session_outcomes(env, uniform_policy(world.n_items, 4), 6000, 5, world.public)
    assert good["clicks"] > rand["clicks"] + 3 * np.hypot(good["clicks_se"], rand["clicks_se"])
    assert good["purchases"] <= good["carts"] <= good["clicks"]
    assert 0 < good["shown_coverage"] <= 1 and 0 <= good["shown_diversity"] <= 1
    assert rand["shown_diversity"] > good["shown_diversity"]  # the category ranker repeats categories
    assert 1 <= good["length"] <= 8
