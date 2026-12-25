"""Policies and surfaces: what a recommendation request is made of.

A *policy* says how to score: which retrievers, how they are merged, which re-rankers run, and how
much exploration is applied. A *surface* says what to score: which of the shopper's items seed the
request (their history, the product being viewed, the cart) and which items are eligible.

Because every model scores from a list of items, any policy can serve any surface. That is what lets
the Lab swap the policy behind a rail without the rail knowing.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from reco import config
from reco.explore.sampler import ExploreConfig

Seed = Literal["history", "last_viewed", "recent", "anchor", "cart", "wishlist", "purchased", "none"]
Scope = Literal[
    "all", "same_l1", "substitute", "complement", "new", "shipping_gap", "cheap", "cheaper", "given"
]


@dataclass(frozen=True)
class RetrieverSpec:
    model: str
    weight: float = 1.0
    n: int = 200


@dataclass(frozen=True)
class PolicySpec:
    id: str
    name: str
    family: str
    description: str
    retrievers: tuple[RetrieverSpec, ...]
    ranker: str | None = None
    rerankers: tuple[str, ...] = ()
    explore: ExploreConfig = field(default_factory=ExploreConfig)
    trained_on: str = "amazon_reviews"
    fallback: str | None = "trending"
    version: str = "1"
    params: dict[str, Any] = field(default_factory=dict)  # settings read by the re-rankers

    @property
    def models(self) -> tuple[str, ...]:
        return tuple(r.model for r in self.retrievers) + ((self.ranker,) if self.ranker else ())

    def config(self) -> dict[str, Any]:
        """Everything that decides what this policy serves, as plain data. Stored with the policy's
        logged decisions (table `policies`) and registered in the model registry."""
        return {
            "retrievers": [{"model": r.model, "weight": r.weight, "n": r.n} for r in self.retrievers],
            "ranker": self.ranker,
            "rerankers": list(self.rerankers),
            "params": dict(self.params),  # re-ranker settings: two policies may differ in these alone
            "exploration": self.explore.to_json(),
            "fallback": self.fallback,
            "trained_on": self.trained_on,
        }

    def config_hash(self) -> str:
        """Sixteen hex digits that change whenever `config()` does."""
        encoded = json.dumps(self.config(), sort_keys=True).encode()
        return hashlib.blake2b(encoded, digest_size=8).hexdigest()


@dataclass(frozen=True)
class SurfaceSpec:
    id: str
    title: str
    seed: Seed
    scope: Scope
    default_policy: str
    subtitle: str | None = None
    kind: Literal["items", "bundles"] = "items"
    exclude_history: bool = False
    needs_seed: bool = False  # a rail that is hidden when the shopper has nothing to seed it with
    k: int = 12
    explore: ExploreConfig | None = None  # overrides the policy's exploration on this surface


# Listings and search results are expected to look ordered, so they explore less than a rail does.
_GENTLE = ExploreConfig(temperature=0.5, epsilon=0.01, pool=200, pool_per_slot=4.0)

# The sixteen surfaces of PLAN.md section 4.2, plus two more: `wishlist_cheaper`, the second half of
# surface 13 ("substitutes and cheaper alternatives") as a rail of its own, and `home_bundles`, the
# home page's "deals" (section 4.1): the dataset has no list prices, so the only real deal here is
# the bundle discount. `default_policy` can be overridden in configs/policies.yaml.
SURFACES: dict[str, SurfaceSpec] = {
    s.id: s
    for s in (
        SurfaceSpec("home_for_you", "Picked for you", "history", "all", "for_you", exclude_history=True),
        SurfaceSpec(
            "home_because_viewed",
            "Because you viewed",
            "last_viewed",
            "all",
            "similar",
            needs_seed=True,
            exclude_history=True,
        ),
        SurfaceSpec("home_trending", "Trending now", "none", "all", "trending"),
        SurfaceSpec("home_new", "New and noteworthy", "history", "new", "new_noteworthy"),
        SurfaceSpec(
            "home_bundles",
            "Bundle deals",
            "recent",
            "complement",
            "complements",
            subtitle="Bought together, and a little cheaper together. The discount is demo pricing.",
            kind="bundles",
            k=8,
        ),
        SurfaceSpec(
            "listing_recommended", "Recommended", "history", "given", "for_you", k=24, explore=_GENTLE
        ),
        SurfaceSpec("pdp_similar", "Similar items", "anchor", "substitute", "similar", needs_seed=True),
        SurfaceSpec(
            "pdp_bundle",
            "Frequently bought together",
            "anchor",
            "complement",
            "complements",
            kind="bundles",
            needs_seed=True,
        ),
        SurfaceSpec(
            "atc_goes_with",
            "Goes well with this",
            "anchor",
            "complement",
            "complements",
            needs_seed=True,
            k=4,
        ),
        SurfaceSpec(
            "cart_complete", "Complete your cart", "cart", "complement", "complements", needs_seed=True, k=8
        ),
        SurfaceSpec(
            "cart_shipping_filler",
            "Add a little, ship for free",
            "cart",
            "shipping_gap",
            "for_you",
            needs_seed=True,
            k=6,
        ),
        SurfaceSpec(
            "cart_bundles",
            "Bundle and save",
            "cart",
            "complement",
            "complements",
            kind="bundles",
            needs_seed=True,
        ),
        SurfaceSpec(
            "checkout_addons", "Last-minute add-ons", "cart", "cheap", "complements", needs_seed=True, k=4
        ),
        SurfaceSpec(
            "wishlist_more",
            "More like your saved items",
            "wishlist",
            "all",
            "similar",
            needs_seed=True,
            exclude_history=True,
        ),
        SurfaceSpec(
            "wishlist_cheaper",
            "Cheaper alternatives",
            "wishlist",
            "cheaper",
            "similar",
            subtitle="The same kind of product as something you saved, at least 10% below its price.",
            needs_seed=True,
            exclude_history=True,
        ),
        SurfaceSpec(
            "order_next",
            "Next you might need",
            "purchased",
            "all",
            "next_item",
            needs_seed=True,
            exclude_history=True,
            k=8,
        ),
        SurfaceSpec("search_rerank", "Results", "history", "given", "for_you", k=24, explore=_GENTLE),
        SurfaceSpec("empty_state", "Popular right now", "none", "all", "trending", k=8),
    )
}


@dataclass
class PolicyBook:
    policies: dict[str, PolicySpec]
    defaults: dict[str, str]  # surface -> policy id
    # The models the chosen deployment profile publishes; None = every saved model may load.
    published: frozenset[str] | None = None

    def default_for(self, surface: str) -> str:
        return self.defaults.get(surface) or SURFACES[surface].default_policy

    def get(self, policy_id: str) -> PolicySpec | None:
        return self.policies.get(policy_id)

    def withheld(self, policy_id: str) -> tuple[str, ...]:
        """The models of a policy that the deployment profile does not publish. A profile that
        lists its models loads no others, so such a policy would serve without them: a pipeline
        loses its ranker, a single-model policy answers through its fallback. Empty when the policy
        can serve as defined, and always empty without a profile."""
        policy = self.policies.get(policy_id)
        if policy is None or self.published is None:
            return ()
        return tuple(sorted(set(policy.models) - self.published))

    def not_routable(self, policy_ids: Iterable[str], surfaces: Iterable[str] = ()) -> str | None:
        """Why a definition that sends traffic of `surfaces` to these policies must not run under
        the deployment profile, or None. Experiments, bandits and rollouts are written once, for the
        full model set; under a profile that withholds models an arm would be served by something
        else than what its name says, and the comparison would be between policies nobody defined.
        A surface's own default under the profile is always allowed (that is the profile's
        decision); a definition may not introduce a policy the profile cannot serve."""
        own = {self.default_for(s) for s in surfaces if s in SURFACES}
        for pid in dict.fromkeys(policy_ids):
            missing = self.withheld(pid)
            if missing and pid not in own:
                return (
                    f"sends traffic to the policy {pid}, which uses {', '.join(missing)}: this deployment "
                    "profile does not publish " + ("that model" if len(missing) == 1 else "those models")
                )
        return None


def parse_policies(doc: dict[str, Any], profile: str | None = None) -> PolicyBook:
    """`profile` picks the surface defaults of one deployment: `profiles.<name>.surfaces` in the
    config is laid over `surfaces`. Every profile in the file is checked, whichever one is asked for."""
    base_explore = doc.get("exploration", {}) or {}
    policies: dict[str, PolicySpec] = {}
    for pid, p in (doc.get("policies") or {}).items():
        retrievers = tuple(
            RetrieverSpec(model=r["model"], weight=float(r.get("weight", 1.0)), n=int(r.get("n", 200)))
            if isinstance(r, dict)
            else RetrieverSpec(model=str(r))
            for r in p.get("retrievers", [])
        )
        if not retrievers:
            raise ValueError(f"policy {pid}: at least one retriever is required")
        explore = ExploreConfig(**{**base_explore, **(p.get("exploration") or {})})
        policies[pid] = PolicySpec(
            id=pid,
            name=p.get("name", pid),
            family=p.get("family", "pipeline"),
            description=" ".join(str(p.get("description", "")).split()),
            retrievers=retrievers,
            ranker=p.get("ranker"),
            rerankers=tuple(p.get("rerankers", ())),
            explore=explore,
            trained_on=p.get("trained_on", "amazon_reviews"),
            fallback=p.get("fallback", "trending"),
            version=str(p.get("version", "1")),
            params=dict(p.get("params") or {}),
        )
    defaults = dict(doc.get("surfaces") or {})
    profiles = {
        str(name): dict((body or {}).get("surfaces") or {})
        for name, body in (doc.get("profiles") or {}).items()
    }
    for where, mapping in [("", defaults)] + [(f"profile {n}: ", m) for n, m in profiles.items()]:
        for surface, pid in mapping.items():
            if surface not in SURFACES:
                raise ValueError(f"{where}unknown surface in policy config: {surface}")
            if pid not in policies:
                raise ValueError(f"{where}surface {surface} points at unknown policy {pid}")
    defaults.update(profiles.get(profile or "", {}))
    published: frozenset[str] | None = None
    for name, body in (doc.get("profiles") or {}).items():
        listed = (body or {}).get("models")
        if listed is None:
            continue
        if not isinstance(listed, list) or not all(isinstance(m, str) for m in listed):
            raise ValueError(f"profile {name}: `models` must be a list of model names")
        if str(name) == (profile or ""):
            published = frozenset(listed)
    for pid, p in policies.items():
        if p.fallback and p.fallback not in policies:
            raise ValueError(f"policy {pid}: unknown fallback {p.fallback}")
    for s in SURFACES.values():
        if defaults.get(s.id, s.default_policy) not in policies:
            raise ValueError(
                f"surface {s.id}: default policy {defaults.get(s.id, s.default_policy)} is not defined"
            )
    return PolicyBook(policies=policies, defaults=defaults, published=published)


def load_policies(path: Path | None = None, profile: str | None = None) -> PolicyBook:
    path = Path(path or config.CONFIGS / "policies.yaml")
    return parse_policies(yaml.safe_load(path.read_text(encoding="utf-8")) or {}, profile)
