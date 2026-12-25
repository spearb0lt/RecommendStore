"""Experiment definitions, read from configs/experiments.yaml.

An experiment names the surfaces it runs on, its variants (each a policy with a weight), a salt, a
status and the metrics it is judged by. Only a `running` experiment assigns anyone. At most one
running experiment may own a surface, because two of them would both want to choose its policy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from reco import config
from reco.experiments.position_bias import SwapConfig
from reco.serving.policy import SURFACES

STATUSES = ("draft", "running", "stopped")
HOLDOUT = "holdout"  # the variant name logged for visitors held out of an experiment
INTERLEAVED = "interleaved"  # the variant name logged for visitors of an interleaving experiment

# per-visitor randomisation; see reco.experiments.analysis for how each one is computed
METRICS = ("ctr", "clicks_per_user", "clickers", "atc_rate", "conversion", "revenue_per_user")
GUARDRAILS = ("latency_ms", "fallback_rate")
INTERLEAVE_METRIC = "interleave_preference"

_ID = re.compile(r"^[a-z0-9][a-z0-9_\-]{0,63}$")
_VARIANT = re.compile(r"^[a-z0-9][a-z0-9_\-]{0,39}$")


def fixed_order(surface: str) -> bool:
    """Surfaces whose order is not the recommender's to shuffle: bundle blocks (the slate becomes a
    priced bundle) and listings or search results (they must look ordered and stay stable across
    pages). Neither interleaving nor the position swap runs there."""
    spec = SURFACES[surface]
    return spec.kind == "bundles" or spec.scope == "given"


@dataclass(frozen=True)
class Variant:
    name: str
    policy: str
    weight: float = 1.0


@dataclass(frozen=True)
class Experiment:
    id: str
    name: str
    surfaces: tuple[str, ...]
    variants: tuple[Variant, ...]
    salt: str
    status: str = "draft"
    description: str = ""
    holdout: float = 0.0  # share of visitors kept out, served the surface default, logged as "holdout"
    primary_metric: str = "ctr"
    guardrails: tuple[str, ...] = ()
    interleave: bool = False
    planned_units: int = 2000  # visitors the experiment is planned for; tunes the sequential test

    @property
    def kind(self) -> str:
        return "interleave" if self.interleave else "ab"

    @property
    def running(self) -> bool:
        return self.status == "running"

    @property
    def shares(self) -> dict[str, float]:
        """Share of the enrolled (not held out) visitors that each variant gets."""
        total = sum(v.weight for v in self.variants)
        return {v.name: v.weight / total for v in self.variants}

    @property
    def expected_shares(self) -> dict[str, float]:
        """Share of all assigned visitors per logged variant name, the reference of the sample-ratio
        check. An interleaving experiment shows everyone the same interleaved list."""
        inside = {INTERLEAVED: 1.0} if self.interleave else self.shares
        out = {name: share * (1.0 - self.holdout) for name, share in inside.items()}
        if self.holdout > 0:
            out[HOLDOUT] = self.holdout
        return out

    def variant(self, name: str) -> Variant | None:
        return next((v for v in self.variants if v.name == name), None)

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "kind": self.kind,
            "status": self.status,
            "surfaces": list(self.surfaces),
            "salt": self.salt,
            "holdout": self.holdout,
            "primary_metric": self.primary_metric,
            "guardrails": list(self.guardrails),
            "planned_units": self.planned_units,
            "variants": [{"name": v.name, "policy": v.policy, "weight": v.weight} for v in self.variants],
        }


@dataclass
class ExperimentBook:
    experiments: dict[str, Experiment] = field(default_factory=dict)
    position_bias: SwapConfig = field(default_factory=SwapConfig)
    problems: list[str] = field(default_factory=list)  # definitions dropped by a tolerant load

    def get(self, experiment_id: str) -> Experiment | None:
        return self.experiments.get(experiment_id)

    def running_on(self, surface: str) -> Experiment | None:
        for exp in self.experiments.values():
            if exp.running and surface in exp.surfaces:
                return exp
        return None

    def swap_for(self, surface: str) -> SwapConfig | None:
        """The swap settings of a surface, or None when the intervention does not run there."""
        cfg = self.position_bias
        if not cfg.enabled or surface not in cfg.surfaces or fixed_order(surface):
            return None
        return cfg


def _experiment(eid: str, raw: dict[str, Any], policies: set[str] | None) -> Experiment:
    if not _ID.match(str(eid)):
        raise ValueError("the id must be 1 to 64 characters of a-z, 0-9, _ and -")
    surfaces = raw.get("surfaces")
    if isinstance(surfaces, str):
        surfaces = [surfaces]
    if not surfaces:
        raise ValueError("at least one surface is required")
    for s in surfaces:
        if s not in SURFACES:
            raise ValueError(f"unknown surface {s}")
    variants = []
    for v in raw.get("variants") or []:
        name, policy, weight = str(v.get("name", "")), str(v.get("policy", "")), float(v.get("weight", 1.0))
        if not _VARIANT.match(name) or name in (HOLDOUT, INTERLEAVED):
            raise ValueError(f"bad variant name {name!r}")
        if policies is not None and policy not in policies:
            raise ValueError(f"variant {name} points at unknown policy {policy}")
        if not (weight > 0):
            raise ValueError(f"variant {name}: the weight must be positive")
        variants.append(Variant(name=name, policy=policy, weight=weight))
    if len(variants) < 2:
        raise ValueError("at least two variants are required (the first one is the control)")
    if len({v.name for v in variants}) != len(variants):
        raise ValueError("variant names must be unique")
    status = str(raw.get("status", "draft"))
    if status not in STATUSES:
        raise ValueError(f"status must be one of {', '.join(STATUSES)}")
    salt = str(raw.get("salt", ""))
    if not salt or len(salt) > 32:
        raise ValueError("a salt of 1 to 32 characters is required")
    holdout = float(raw.get("holdout", 0.0))
    if not (0.0 <= holdout < 1.0):
        raise ValueError("holdout must be in [0, 1)")
    interleave = bool(raw.get("interleave", False))
    if interleave:
        if len(variants) != 2:
            raise ValueError("an interleaving experiment compares exactly two policies")
        fixed = [s for s in surfaces if fixed_order(s)]
        if fixed:
            raise ValueError(f"interleaving cannot run on {', '.join(fixed)}: the order there is fixed")
    primary = str(raw.get("primary_metric", INTERLEAVE_METRIC if interleave else "ctr"))
    allowed = (INTERLEAVE_METRIC,) if interleave else METRICS
    if primary not in allowed:
        raise ValueError(f"primary_metric must be one of {', '.join(allowed)}")
    guardrails = tuple(str(g) for g in raw.get("guardrails") or ())
    for g in guardrails:
        if g not in GUARDRAILS + METRICS:
            raise ValueError(f"unknown guardrail {g}")
    planned = int(raw.get("planned_units", 2000))
    if planned < 2:
        raise ValueError("planned_units must be at least 2")
    return Experiment(
        id=str(eid),
        name=str(raw.get("name", eid))[:160],
        description=" ".join(str(raw.get("description", "")).split()),
        surfaces=tuple(surfaces),
        variants=tuple(variants),
        salt=salt,
        status=status,
        holdout=holdout,
        primary_metric=primary,
        guardrails=guardrails,
        interleave=interleave,
        planned_units=planned,
    )


def _swap(raw: dict[str, Any]) -> SwapConfig:
    surfaces = tuple(raw.get("surfaces") or ())
    for s in surfaces:
        if s not in SURFACES:
            raise ValueError(f"unknown surface {s}")
        if fixed_order(s):
            raise ValueError(f"the position swap cannot run on {s}: the order there is fixed")
    return SwapConfig(
        enabled=bool(raw.get("enabled", False)),
        rate=float(raw.get("rate", 0.1)),
        top_k=int(raw.get("top_k", 6)),
        swap_prob=float(raw.get("swap_prob", 0.5)),
        surfaces=surfaces,
    )


def parse_experiments(
    doc: dict[str, Any] | None, policies: set[str] | None = None, strict: bool = True
) -> ExperimentBook:
    """Build the book. `policies` are the known policy ids (None skips that check).

    A strict parse raises on the first problem (the CLI and the tests of the shipped file). A tolerant
    parse drops the offending definition and records why, so a bad experiment can never take a
    recommendation request down with it.
    """
    doc = doc or {}
    book = ExperimentBook()

    def problem(where: str, exc: Exception) -> None:
        if strict:
            raise ValueError(f"{where}: {exc}") from exc
        book.problems.append(f"{where}: {exc}")

    try:
        book.position_bias = _swap(doc.get("position_bias") or {})
    except (ValueError, TypeError) as exc:
        problem("position_bias", exc)
    owner: dict[str, str] = {}
    for eid, raw in (doc.get("experiments") or {}).items():
        try:
            exp = _experiment(str(eid), raw or {}, policies)
            if exp.running:
                for s in exp.surfaces:
                    if s in owner:
                        raise ValueError(f"surface {s} already has the running experiment {owner[s]}")
                for s in exp.surfaces:
                    owner[s] = exp.id
            book.experiments[exp.id] = exp
        except (ValueError, TypeError, AttributeError) as exc:
            problem(f"experiment {eid}", exc)
    return book


def load_experiments(
    path: Path | None = None, policies: set[str] | None = None, strict: bool = True
) -> ExperimentBook:
    path = Path(path or config.CONFIGS / "experiments.yaml")
    if not path.is_file():
        return ExperimentBook()
    return parse_experiments(yaml.safe_load(path.read_text(encoding="utf-8")), policies, strict)
