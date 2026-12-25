"""Definitions of the live policy-selection bandit: what is accepted, what is refused, and the shipped file."""

from __future__ import annotations

import numpy as np
import pytest

from reco.bandits import live
from reco.bandits.config import load_selectors, parse_selectors
from reco.experiments.config import load_experiments
from reco.serving.policy import load_policies

POLICIES = {"trending", "popular", "itemknn", "for_you"}


def _doc(**over):
    sel = {"surface": "home_trending", "arms": ["trending", "popular"], "status": "running"}
    return {"policy_selection": {"rail": sel | over}}


def test_a_definition_is_read_with_its_defaults():
    sel = parse_selectors(_doc(), POLICIES).get("rail")
    assert sel.running and sel.arms == ("trending", "popular") and sel.algorithm == "thompson"
    assert sel.floor == live.DEFAULT_FLOOR and sel.reward == "engagement"
    assert sel.discount == 1.0  # no half-life: never forgets
    half = parse_selectors(_doc(half_life_updates=700), POLICIES).get("rail")
    assert half.discount**700 == pytest.approx(0.5)
    assert parse_selectors(None).selectors == {} and parse_selectors({}).running_on("home_trending") is None


@pytest.mark.parametrize(
    "over",
    [
        {"surface": "no_such_surface"},
        {"surface": "listing_recommended"},  # one order per day across pages: not a per-request choice
        {"surface": "pdp_bundle"},  # becomes a priced bundle
        {"arms": ["trending"]},
        {"arms": ["trending", "trending"]},
        {"arms": ["trending", "no_such_policy"]},
        {"arms": [f"p{i}" for i in range(9)]},
        {"floor": 0.0},  # an arm that can never be served has no propensity to log
        {"floor": 0.6},  # two arms cannot both keep 60%
        {"algorithm": "ucb"},  # deterministic given the state: never served
        {"reward": "revenue"},
        {"status": "paused"},
        {"half_life_updates": 0},
        {"window_minutes": -1},
        {"typo_key": 1},
    ],
)
def test_bad_definitions_are_refused(over):
    with pytest.raises(ValueError, match="bandit rail"):
        parse_selectors(_doc(**over), POLICIES | {f"p{i}" for i in range(9)})
    book = parse_selectors(_doc(**over), POLICIES | {f"p{i}" for i in range(9)}, strict=False)
    assert book.selectors == {} and len(book.problems) == 1  # dropped and reported, serving goes on


def test_one_running_selector_per_surface():
    doc = _doc()
    doc["policy_selection"]["second"] = dict(doc["policy_selection"]["rail"])
    with pytest.raises(ValueError, match="already has the running selector rail"):
        parse_selectors(doc, POLICIES)
    doc["policy_selection"]["second"]["status"] = "off"
    book = parse_selectors(doc, POLICIES)
    assert book.running_on("home_trending").id == "rail" and len(book.selectors) == 2


def test_the_shipped_file_is_valid_and_does_not_collide_with_a_running_experiment():
    policies = load_policies()
    book = load_selectors(policies=set(policies.policies), strict=True)
    assert book.problems == []
    experiments = load_experiments(policies=set(policies.policies), strict=True)
    for sel in book.selectors.values():
        if not sel.running:
            continue
        # the surface default is an arm, so the bandit can always fall back to what was served before
        assert policies.default_for(sel.surface) in sel.arms
        # an experiment would silently take the surface over: the shipped files must not do that
        assert experiments.running_on(sel.surface) is None
        assert sel.floor * len(sel.arms) < 1.0


def test_draw_matches_choose_and_follows_the_vector():
    state = live.update_many(
        live.new_state(["a", "b", "c"]), ["a"] * 30 + ["b"] * 30, [1.0] * 30 + [0.0] * 30
    )
    probs = live.probabilities(state, floor=0.05)
    assert sum(probs.values()) == pytest.approx(1.0) and min(probs.values()) >= 0.05 - 1e-12
    for u in (0.0, 0.2, 0.5, 0.93, 0.999999):
        assert live.draw(probs, u) == live.choose(state, u=u, floor=0.05)
    rng = np.random.default_rng(0)
    arms = [live.draw(probs, float(u)).arm for u in rng.random(20_000)]
    for arm, p in probs.items():
        assert arms.count(arm) / len(arms) == pytest.approx(p, abs=0.012)
    choice = live.draw(probs, 0.5)
    assert choice.propensity == probs[choice.arm]  # the logged propensity is the probability drawn with
