"""The reward presets of PLAN.md section 8.3 as functions of a logged interaction. NumPy only.

A logged interaction is a click on an item, possibly followed by an add-to-cart and a purchase. A
preset turns it into one number:

    r = click + cart * [added to cart] + [purchased] * (purchase + revenue * price / reference price)
        + novelty * novelty(item) + lambda * diversity * [the item's category differs from the last one]

The names are the names of the rule-based presets in `reco.rerank.rules.PRESETS` (a test holds the two
lists equal). Those re-rank a candidate pool with fixed weights; these are the rewards a policy is
trained under, so they are the learned counterpart.

What is taken from the literature and what is a choice of this project:

- Click and purchase rewards and the sweep of their ratio follow Xin et al. (SIGIR 2020, arXiv
  2006.05779), whose paper fixes r_purchase / r_click = 5 and sweeps it.
- The novelty and diversity terms follow the idea of SMORL (Stamenkovic et al., WSDM 2022, arXiv
  2110.15097), which rewards the *predicted* item: novelty 1 when it is outside the 10% most popular
  items, diversity 1 - cos(last item, predicted item). Here both terms are computed on the *logged*
  item, novelty is continuous in the item's popularity, and diversity is a category switch, because a
  policy may not read the simulator's latent factors. That is this project's design, not SMORL's.
- The constrained preset is a Lagrangian relaxation: the multiplier lambda of the diversity term is
  raised while the measured intra-list diversity of the policy's lists is below the floor and lowered
  otherwise (`reco.rl.sqn`). The floor is a business choice.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from reco.sim.behavior import RewardSpec

PRESET_NAMES = ("engagement", "conversion", "revenue", "discovery", "balanced", "constrained")
DEFAULT_RATIO = 5.0  # purchase : click
CART_SHARE = 0.6  # cart reward as a share of the purchase reward (3 : 5 in PLAN.md section 8.3)
RATIO_SWEEP = (1.0, 2.0, 5.0, 10.0, 20.0)


@dataclass(frozen=True)
class RewardPreset:
    name: str
    description: str
    expected: str  # the effect PLAN.md expects to see; a hypothesis that the measurements test
    click: float = 0.0
    cart: float = 0.0
    purchase: float = 0.0
    revenue: float = 0.0
    novelty: float = 0.0
    diversity: float = 0.0
    diversity_floor: float | None = None  # set for the constrained preset only

    @property
    def constrained(self) -> bool:
        return self.diversity_floor is not None

    def sim_spec(self) -> RewardSpec:
        """The part of the reward the simulator can pay out per position (no novelty, no diversity)."""
        return RewardSpec(self.name, self.click, self.cart, self.purchase, self.revenue)

    def formula(self) -> str:
        parts = []
        if self.click:
            parts.append(f"{self.click:g} per click")
        if self.cart:
            parts.append(f"{self.cart:g} per add-to-cart")
        if self.purchase:
            parts.append(f"{self.purchase:g} per purchase")
        if self.revenue:
            parts.append(f"{self.revenue:g} x price / reference price per purchase")
        if self.novelty:
            parts.append(f"{self.novelty:g} x novelty of the item")
        if self.constrained:
            parts.append(
                f"lambda x category switch, lambda set by the diversity floor {self.diversity_floor:g}"
            )
        elif self.diversity:
            parts.append(f"{self.diversity:g} per category switch")
        return " + ".join(parts)


def conversion(ratio: float = DEFAULT_RATIO) -> RewardPreset:
    """Click = 1, purchase = `ratio`, cart = 0.6 x ratio; ratio 5 is the 1 : 3 : 5 of the plan."""
    return RewardPreset(
        "conversion" if ratio == DEFAULT_RATIO else f"conversion_x{ratio:g}",
        f"Clicks count 1, carts {CART_SHARE * ratio:g}, purchases {ratio:g}.",
        "Shifts toward items that close.",
        click=1.0,
        cart=CART_SHARE * ratio,
        purchase=ratio,
    )


def mix(name: str, parts: dict[str, float], description: str, expected: str) -> RewardPreset:
    """A weighted sum of presets: every reward component is the weighted sum of the parts' components."""
    out = {"click": 0.0, "cart": 0.0, "purchase": 0.0, "revenue": 0.0, "novelty": 0.0, "diversity": 0.0}
    for part, weight in parts.items():
        p = PRESETS[part]
        for key in out:
            out[key] += weight * getattr(p, key)
    return RewardPreset(name, description, expected, **out)


PRESETS: dict[str, RewardPreset] = {
    "engagement": RewardPreset(
        "engagement",
        "Every click counts 1; nothing else counts.",
        "Popular, eye-catching items; low diversity.",
        click=1.0,
    ),
    "conversion": conversion(),
    "revenue": RewardPreset(
        "revenue",
        "A purchase counts its price (relative to the reference price); clicks alone count nothing.",
        "Shifts toward higher-priced items.",
        revenue=1.0,
    ),
}
PRESETS["discovery"] = replace(
    PRESETS["conversion"],
    name="discovery",
    description="The conversion reward plus a bonus that grows as the item gets less popular.",
    expected="Wider catalog coverage, lower popularity.",
    novelty=2.0,
)
BALANCED_WEIGHTS = {"engagement": 0.25, "conversion": 0.25, "revenue": 0.25, "discovery": 0.25}
PRESETS["balanced"] = mix(
    "balanced",
    BALANCED_WEIGHTS,
    "An equal-weight sum of the engagement, conversion, revenue and discovery rewards.",
    "In between.",
)
PRESETS["constrained"] = replace(
    PRESETS["revenue"],
    name="constrained",
    description="The revenue reward plus a priced category-switch term that holds list diversity at a floor.",
    expected="Revenue-leaning but not collapsed.",
    diversity=1.0,
    # Intra-list diversity (share of item pairs in a top-10 list from different top-level categories).
    # Set on 2026-12-25 after measuring the unconstrained revenue preset at 0.48 on the 3,000-item
    # simulated world (seed 0), so that the constraint binds. The value is the owner's to choose.
    diversity_floor=0.6,
)
assert tuple(PRESETS) == PRESET_NAMES


def balanced(weights: dict[str, float]) -> RewardPreset:
    """The balanced preset with other weights (the Lab's slider)."""
    return mix("balanced", weights, "A weighted sum of the other rewards.", "In between.")


def item_novelty(pop: np.ndarray) -> np.ndarray:
    """Novelty of every item in [0, 1]: 0 for the most popular item, 1 for the least popular, linear in
    log popularity. Computed from the popularity the policy is allowed to see."""
    lp = np.log1p(np.asarray(pop, dtype=np.float64))
    span = float(lp.max() - lp.min())
    return np.zeros_like(lp) if span < 1e-12 else (lp.max() - lp) / span


def interaction_reward(
    preset: RewardPreset,
    cart: np.ndarray,
    purchase: np.ndarray,
    price: np.ndarray,
    novelty: np.ndarray | None = None,
    switched: np.ndarray | None = None,
    ref_price: float = 1.0,
    lam: float | None = None,
) -> np.ndarray:
    """Reward of each logged interaction (each row is a click) under `preset`.

    `lam` overrides the weight of the diversity term; the constrained preset passes its multiplier.
    """
    cart = np.asarray(cart, dtype=np.float64)
    purchase = np.asarray(purchase, dtype=np.float64)
    r = preset.click + preset.cart * cart
    r = r + purchase * (preset.purchase + preset.revenue * np.asarray(price, dtype=np.float64) / ref_price)
    if preset.novelty and novelty is not None:
        r = r + preset.novelty * np.asarray(novelty, dtype=np.float64)
    weight = preset.diversity if lam is None else lam
    if weight and switched is not None:
        r = r + weight * np.asarray(switched, dtype=np.float64)
    return r
