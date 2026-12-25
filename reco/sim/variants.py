"""Named simulator variants: the base model and deliberately different ones. SIMULATED DATA.

The base behaviour is calibrated to the world once (`reco.sim.behavior.calibrate`). A variant changes
one assumption and is *not* recalibrated, so it is a genuinely different world, not the same world
described differently. PLAN.md section 8.4, rule 2: every result is reported over several of these,
and a ranking of policies that flips under a small perturbation is a finding, not a nuisance.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from reco import config
from reco.sim.behavior import BehaviorConfig, FunnelTargets, RewardSpec, calibrate
from reco.sim.env import SlateEnv
from reco.sim.world import World

VARIANTS: dict[str, dict[str, Any]] = {
    "base": {
        "label": "Base",
        "what": "A shopper looks at position k with probability 1/k, so the first slot is seen most.",
        "changes": {},
    },
    "steep_examination": {
        "label": "Steeper position bias",
        "what": "Attention falls off faster down the slate: 1/k^1.8 instead of 1/k.",
        "changes": {"pbm_eta": 1.8},
    },
    "flat_examination": {
        "label": "Flatter position bias",
        "what": "Attention falls off slowly down the slate: 1/k^0.4 instead of 1/k.",
        "changes": {"pbm_eta": 0.4},
    },
    "cascade": {
        "label": "Cascade reading",
        "what": "The shopper reads top-down and may stop after each item, more often after a click.",
        "changes": {"examination": "cascade"},
    },
    "single_choice": {
        "label": "Single choice",
        "what": "The shopper weighs the whole slate and clicks at most one item (multinomial logit).",
        "changes": {"examination": "mnl"},
    },
    "redundancy": {
        "label": "Redundancy penalty",
        "what": "An item is less attractive for every item of the same shelf shown above it.",
        "changes": {"redundancy": 1.0},
    },
    "noisy_taste": {
        "label": "Noisier taste",
        "what": "Three times as much of a shopper's taste is unrelated to the history.",
        "changes": {"taste_noise": 1.05},
    },
    "price_sensitive": {
        "label": "Shifted price sensitivity",
        "what": "Price pressure on cart and purchase is 2.5 times as strong.",
        "changes": {"price_scale": 2.5},
    },
    "drift": {
        "label": "Drifting appeal",
        "what": "Item appeal moves over time (amplitude 1 logit); logs and truth can be taken at different times.",
        "changes": {"drift_amp": 1.0, "drift_period": 1.0},
    },
}

_BASE_CACHE: dict[tuple[int, int], BehaviorConfig] = {}
# benchmark directories under data/benchmarks/ whose manifest gives funnel counts, in order of preference:
# the multi-category month prepared in Colab, then its small electronics-store sibling
FUNNEL_BENCHMARKS = ("rees46", "rees46_electronics")


def funnel_targets(root: Path | None = None) -> FunnelTargets:
    """Funnel targets measured on REES46 when its manifest is on disk, else the assumed defaults.

    Only the totals in `manifest.json` (`stats.by_event`) are read. The returned `source` says which
    case applies, and every document that shows the rates prints it.
    """
    root = Path(root) if root is not None else config.DATA / "benchmarks"
    for name in FUNNEL_BENCHMARKS:
        path = root / name / "manifest.json"
        if not path.is_file():
            continue
        try:
            by_event = json.loads(path.read_text(encoding="utf-8"))["stats"]["by_event"]
            return FunnelTargets.from_event_counts(
                int(by_event["view"]), int(by_event["cart"]), int(by_event["purchase"]), source=name
            )
        except (KeyError, TypeError, ValueError):
            continue
    return FunnelTargets()


def base_behavior(world: World, targets: FunnelTargets | None = None, seed: int = 0) -> BehaviorConfig:
    """The calibrated base behaviour for this world (cached per world object)."""
    key = (id(world), seed)
    if targets is not None:
        return calibrate(world, BehaviorConfig(), targets, seed=seed)
    if key not in _BASE_CACHE:
        _BASE_CACHE[key] = calibrate(world, BehaviorConfig(), funnel_targets(), seed=seed)
    return _BASE_CACHE[key]


def behavior_for(world: World, variant: str = "base", **overrides: Any) -> BehaviorConfig:
    if variant not in VARIANTS:
        raise KeyError(f"unknown simulator variant {variant!r}; choose from {sorted(VARIANTS)}")
    return replace(base_behavior(world), **{**VARIANTS[variant]["changes"], **overrides})


def make_env(
    world: World,
    variant: str = "base",
    *,
    reward: str | RewardSpec = "engagement",
    behavior_overrides: dict[str, Any] | None = None,
    **env_kwargs: Any,
) -> SlateEnv:
    spec = RewardSpec.preset(reward) if isinstance(reward, str) else reward
    behavior = behavior_for(world, variant, **(behavior_overrides or {}))
    return SlateEnv(world, behavior, reward=spec, variant=variant, **env_kwargs)
