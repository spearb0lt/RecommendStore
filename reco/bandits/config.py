"""Definitions of the live policy-selection bandits, read from configs/bandits.yaml.

A selector owns one surface and a handful of arms, each a policy from configs/policies.yaml. On
every logged request of that surface it draws the policy that serves it (`reco.bandits.live`).
A running experiment on the same surface takes precedence, and so does an explicit policy choice
in the Lab: the bandit only ever decides requests nobody else has decided.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from reco import config
from reco.bandits import live
from reco.serving.policy import SURFACES

STATUSES = ("off", "running")
_ID = re.compile(r"^[a-z0-9][a-z0-9_\-]{0,63}$")
MAX_ARMS = 8  # more arms than this cannot learn from a trickle of visitors, and 1 / floor bounds it anyway


def fixed_order(surface: str) -> bool:
    """Bundle blocks and listings: the first becomes a priced bundle, the second must keep one order
    across pages for a day. A per-request choice of policy fits neither."""
    spec = SURFACES[surface]
    return spec.kind == "bundles" or spec.scope == "given"


@dataclass(frozen=True)
class Selector:
    id: str
    name: str
    surface: str
    arms: tuple[str, ...]
    status: str = "off"
    description: str = ""
    algorithm: str = "thompson"
    floor: float = live.DEFAULT_FLOOR  # every arm keeps at least this probability
    half_life_updates: float | None = (
        None  # observations after which old evidence counts half; None: never forget
    )
    reward: str = "engagement"  # a key of reco.bandits.live.REWARD_WEIGHTS
    window_minutes: float = 30.0  # how long an impression waits for its outcomes before it is settled
    refresh_seconds: float = 30.0  # how often a serving process re-reads the state and settles

    @property
    def running(self) -> bool:
        return self.status == "running"

    @property
    def discount(self) -> float:
        return 1.0 if self.half_life_updates is None else live.half_life_to_discount(self.half_life_updates)

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "surface": self.surface,
            "status": self.status,
            "arms": list(self.arms),
            "algorithm": self.algorithm,
            "floor": self.floor,
            "half_life_updates": self.half_life_updates,
            "reward": self.reward,
            "window_minutes": self.window_minutes,
        }


@dataclass
class SelectorBook:
    selectors: dict[str, Selector] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)  # definitions dropped by a tolerant load

    def get(self, selector_id: str) -> Selector | None:
        return self.selectors.get(selector_id)

    def running_on(self, surface: str) -> Selector | None:
        for sel in self.selectors.values():
            if sel.running and sel.surface == surface:
                return sel
        return None


def _selector(key: str, raw: dict[str, Any], policies: set[str] | None) -> Selector:
    if not _ID.match(key):
        raise ValueError("the id must be lower-case letters, digits, '_' or '-', at most 64 characters")
    unknown = set(raw) - {
        "name", "description", "surface", "arms", "status", "algorithm", "floor", "half_life_updates",
        "reward", "window_minutes", "refresh_seconds",
    }  # fmt: skip
    if unknown:
        raise ValueError(f"unknown keys {sorted(unknown)}")
    surface = raw.get("surface")
    if surface not in SURFACES:
        raise ValueError(f"unknown surface {surface!r}")
    if fixed_order(surface):
        raise ValueError(
            f"surface {surface} is a bundle block or a listing: its policy is not chosen per request"
        )
    arms = tuple(str(a) for a in raw.get("arms") or ())
    if len(arms) < 2 or len(set(arms)) != len(arms):
        raise ValueError("arms must be at least two distinct policy ids")
    if len(arms) > MAX_ARMS:
        raise ValueError(f"at most {MAX_ARMS} arms")
    if policies is not None and (missing := [a for a in arms if a not in policies]):
        raise ValueError(f"arms name unknown policies {missing}")
    status = str(raw.get("status", "off"))
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    algorithm = str(raw.get("algorithm", "thompson"))
    if algorithm not in live.ALGORITHMS:
        raise ValueError(f"algorithm must be one of {live.ALGORITHMS}")
    floor = float(raw.get("floor", live.DEFAULT_FLOOR))
    if not 0.0 < floor <= 1.0 / len(arms):
        raise ValueError(
            "floor must be above 0 (no arm may become impossible) and at most 1 / number of arms"
        )
    half_life = raw.get("half_life_updates")
    if half_life is not None and float(half_life) <= 0:
        raise ValueError("half_life_updates must be positive, or left out to never forget")
    reward = str(raw.get("reward", "engagement"))
    if reward not in live.REWARD_WEIGHTS:
        raise ValueError(f"reward must be one of {sorted(live.REWARD_WEIGHTS)}")
    window = float(raw.get("window_minutes", 30.0))
    refresh = float(raw.get("refresh_seconds", 30.0))
    if window < 0 or refresh < 0:
        raise ValueError("window_minutes and refresh_seconds cannot be negative")
    return Selector(
        id=key,
        name=str(raw.get("name") or key),
        description=" ".join(str(raw.get("description", "")).split()),
        surface=surface,
        arms=arms,
        status=status,
        algorithm=algorithm,
        floor=floor,
        half_life_updates=None if half_life is None else float(half_life),
        reward=reward,
        window_minutes=window,
        refresh_seconds=refresh,
    )


def parse_selectors(
    doc: dict[str, Any] | None, policies: set[str] | None = None, strict: bool = True
) -> SelectorBook:
    """Build the book from the parsed YAML. `strict` raises on the first bad definition; otherwise a
    bad one is dropped and reported in `problems`, so a typo never takes serving down."""
    book = SelectorBook()
    owners: dict[str, str] = {}
    for key, raw in ((doc or {}).get("policy_selection") or {}).items():
        try:
            if not isinstance(raw, dict):
                raise ValueError("a selector is a mapping")
            sel = _selector(str(key), raw, policies)
            if sel.running and sel.surface in owners:
                raise ValueError(
                    f"surface {sel.surface} already has the running selector {owners[sel.surface]}"
                )
        except ValueError as exc:
            if strict:
                raise ValueError(f"bandit {key}: {exc}") from exc
            book.problems.append(f"{key}: {exc}")
            continue
        if sel.running:
            owners[sel.surface] = sel.id
        book.selectors[sel.id] = sel
    return book


def load_selectors(
    path: Path | None = None, policies: set[str] | None = None, strict: bool = True
) -> SelectorBook:
    path = Path(path or config.CONFIGS / "bandits.yaml")
    if not path.is_file():
        return SelectorBook()
    return parse_selectors(yaml.safe_load(path.read_text(encoding="utf-8")), policies, strict)
