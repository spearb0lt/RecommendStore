"""How a simulated shopper responds to a slate. SIMULATED DATA; every rate here is an assumption.

A slate of K items is shown. For each position:

    attraction   p_k = sigmoid(intercept + pref_scale * <taste, item factor> + cat_scale * category affinity
                               + quality_scale * item quality - redundancy * (same-shelf items above it)
                               - satiation * log1p(session exposure of the category) - repeat penalty)
    examination  one of three models (`examination`):
                   "pbm"      position-based: examined with probability theta_k = (k + 1) ** -pbm_eta,
                              independently of everything else
                   "cascade"  read top-down; after an examined item the shopper continues with
                              probability cascade_skip (no click) or cascade_click (click)
                   "mnl"      the shopper considers the whole slate and clicks at most one item:
                              P(click k) = theta_k e^{u_k} / (1 + sum_j theta_j e^{u_j})
    click        examined and attracted
    add to cart  given a click: sigmoid(cart_intercept + cart_quality * quality
                                        - price_scale * price_sens * (log price - shopper's reference))
    purchase     given a cart: sigmoid(purchase_intercept - 0.5 * price_scale * price_sens * (same price gap))

The three examination models differ in what a position's reward may depend on, which is exactly what
separates the slate estimators: under "pbm" (with redundancy 0) the item at the position is enough;
under "cascade" the positions above matter; under "mnl" the whole slate matters.

Funnel rates. The plan calls for rates calibrated to REES46. `FunnelTargets.from_event_counts` turns
a benchmark's view, cart and purchase counts into the two funnel targets, reading a recommendation
click as a product view; `reco.sim.variants.funnel_targets` applies it to the REES46 manifest when one
is on disk and falls back to the assumed round numbers otherwise. The attraction of a random item has
no counterpart in a log without impressions and stays an assumption either way.

`expected_position_rewards` gives the exact expected reward of each position for all three models, so
a policy's true value needs Monte Carlo only over shoppers and slates, not over clicks.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from reco.sim.world import Users, World

EXAMINATION_MODELS = ("pbm", "cascade", "mnl")


@dataclass(frozen=True)
class RewardSpec:
    """Reward of one position: click * w_click + cart * w_cart + purchase * (w_purchase + w_revenue * price)."""

    name: str = "engagement"
    click: float = 1.0
    cart: float = 0.0
    purchase: float = 0.0
    revenue: float = 0.0

    @classmethod
    def preset(cls, name: str) -> RewardSpec:
        """The three presets of PLAN.md section 8.3 that are plain functions of the outcome."""
        presets = {
            "engagement": cls("engagement", 1.0, 0.0, 0.0, 0.0),
            "conversion": cls("conversion", 1.0, 3.0, 5.0, 0.0),
            "revenue": cls("revenue", 0.0, 0.0, 0.0, 1.0),
        }
        return presets[name]


@dataclass(frozen=True)
class FunnelTargets:
    """Calibration targets. The defaults are ASSUMED values, not measured ones."""

    random_item_attraction: float = 0.03  # mean attraction of a uniformly random item; always assumed
    cart_given_click: float = 0.25
    purchase_given_cart: float = 0.50
    source: str = "assumed"

    @classmethod
    def from_event_counts(
        cls, views: int, carts: int, purchases: int, source: str, random_item_attraction: float = 0.03
    ) -> FunnelTargets:
        """Funnel targets from an event log's totals: carts per product view and purchases per cart.

        A click on a recommendation opens a product page, so P(cart | click) is read as carts / views.
        These are store-wide rates over all traffic, not rates of recommendation traffic.
        """
        if views <= 0 or carts <= 0 or purchases < 0:
            raise ValueError("views and carts must be positive and purchases non-negative")
        return cls(
            random_item_attraction=random_item_attraction,
            cart_given_click=min(carts / views, 0.99),
            purchase_given_cart=min(purchases / carts, 0.99),
            source=source,
        )


@dataclass(frozen=True)
class BehaviorConfig:
    examination: str = "pbm"
    pbm_eta: float = 1.0
    cascade_skip: float = 0.85
    cascade_click: float = 0.55
    intercept: float = -3.5
    pref_scale: float = 4.0
    cat_scale: float = 1.0
    quality_scale: float = 0.35
    redundancy: float = 0.0
    satiation: float = 0.5
    repeat_penalty: float = 3.0
    cart_intercept: float = -1.1
    cart_quality: float = 0.5
    purchase_intercept: float = 0.0
    price_scale: float = 1.0
    taste_noise: float | None = None  # None keeps the world's value
    drift_amp: float = 0.0  # amplitude of a slow change of item appeal over time
    drift_period: float = 1.0
    step_cost: float = 1.0
    boredom_cost: float = 1.5
    click_gain: float = 0.6

    def __post_init__(self) -> None:
        if self.examination not in EXAMINATION_MODELS:
            raise ValueError(f"examination must be one of {EXAMINATION_MODELS}")

    def theta(self, k: int) -> np.ndarray:
        """Position weights (examination probabilities under "pbm")."""
        return np.power(np.arange(1, k + 1, dtype=np.float64), -self.pbm_eta)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def drift_offsets(world: World, cfg: BehaviorConfig, time: float) -> np.ndarray | None:
    """Per-item change of appeal at `time`: amp * sin(2 pi time / period + phase_i), phase fixed per item."""
    if cfg.drift_amp == 0.0:
        return None
    phase = (np.arange(world.n_items) * 0.6180339887498949) % 1.0  # a fixed, well-spread phase
    return cfg.drift_amp * np.sin(2.0 * np.pi * (time / cfg.drift_period + phase))


def attraction_logits(
    world: World,
    users: Users,
    items: np.ndarray,
    cfg: BehaviorConfig,
    exposure: np.ndarray | None = None,
    time: float = 0.0,
    slate: bool = True,
) -> np.ndarray:
    """Ground-truth attraction logit of each (shopper, item), [B, K].

    With `slate=True` the items are an ordered slate and the within-slate redundancy applies; with
    `slate=False` they are an unordered candidate set.
    """
    items = np.asarray(items, dtype=np.int64)
    rows = np.arange(len(users))[:, None]
    z = cfg.intercept + cfg.pref_scale * np.einsum(
        "bd,bkd->bk", users.vec, world.item_vec[items], optimize=True
    )
    z = z + cfg.cat_scale * users.cat_aff[rows, world.item_cat_l1[items]]
    z = z + cfg.quality_scale * world.item_quality[items]
    drift = drift_offsets(world, cfg, time)
    if drift is not None:
        z = z + drift[items]
    if cfg.repeat_penalty:
        seen = (items[:, :, None] == users.history[:, None, :]).any(axis=2)
        z = z - cfg.repeat_penalty * seen
    if exposure is not None and cfg.satiation:
        z = z - cfg.satiation * np.log1p(exposure[rows, world.item_cat_l1[items]])
    if slate and cfg.redundancy:
        leaf = world.item_cat[items]
        same = leaf[:, :, None] == leaf[:, None, :]
        above = np.tril(np.ones((items.shape[1], items.shape[1]), dtype=bool), k=-1)
        z = z - cfg.redundancy * (same & above[None]).sum(axis=2)
    return z.astype(np.float64)


def funnel_probabilities(
    world: World, users: Users, items: np.ndarray, cfg: BehaviorConfig
) -> tuple[np.ndarray, np.ndarray]:
    """P(cart | click) and P(purchase | cart), each [B, K]."""
    items = np.asarray(items, dtype=np.int64)
    gap = world.log_price[items] - users.ref_logprice[:, None]
    pressure = cfg.price_scale * users.price_sens[:, None] * gap
    p_cart = sigmoid(cfg.cart_intercept + cfg.cart_quality * world.item_quality[items] - pressure)
    p_purchase = sigmoid(cfg.purchase_intercept - 0.5 * pressure)
    return p_cart, p_purchase


def click_probabilities(attraction: np.ndarray, cfg: BehaviorConfig) -> np.ndarray:
    """Exact marginal click probability of each position, [B, K]."""
    p = np.asarray(attraction, dtype=np.float64)
    k = p.shape[1]
    theta = cfg.theta(k)
    if cfg.examination == "pbm":
        return p * theta[None, :]
    if cfg.examination == "cascade":
        out = np.empty_like(p)
        examined = np.ones(len(p))
        for j in range(k):
            out[:, j] = examined * p[:, j]
            examined = examined * (p[:, j] * cfg.cascade_click + (1.0 - p[:, j]) * cfg.cascade_skip)
        return out
    odds = theta[None, :] * p / np.maximum(1.0 - p, 1e-12)  # theta_k * e^{u_k}
    return odds / (1.0 + odds.sum(axis=1, keepdims=True))


def position_values(
    world: World, users: Users, items: np.ndarray, cfg: BehaviorConfig, reward: RewardSpec
) -> np.ndarray:
    """Expected reward of a position given a click there, [B, K]."""
    p_cart, p_purchase = funnel_probabilities(world, users, items, cfg)
    price = world.item_price[np.asarray(items, dtype=np.int64)]
    return reward.click + p_cart * (reward.cart + p_purchase * (reward.purchase + reward.revenue * price))


def expected_position_rewards(
    world: World,
    users: Users,
    items: np.ndarray,
    cfg: BehaviorConfig,
    reward: RewardSpec,
    exposure: np.ndarray | None = None,
    time: float = 0.0,
) -> np.ndarray:
    """Exact expected reward of each position of a slate, [B, K]."""
    attraction = sigmoid(attraction_logits(world, users, items, cfg, exposure, time))
    return click_probabilities(attraction, cfg) * position_values(world, users, items, cfg, reward)


def sample_clicks(
    attraction: np.ndarray, cfg: BehaviorConfig, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Draw (examined, click), each boolean [B, K]."""
    p = np.asarray(attraction, dtype=np.float64)
    b, k = p.shape
    theta = cfg.theta(k)
    if cfg.examination == "pbm":
        examined = rng.random((b, k)) < theta[None, :]
        return examined, examined & (rng.random((b, k)) < p)
    if cfg.examination == "cascade":
        examined = np.zeros((b, k), dtype=bool)
        click = np.zeros((b, k), dtype=bool)
        reading = np.ones(b, dtype=bool)
        for j in range(k):
            examined[:, j] = reading
            click[:, j] = reading & (rng.random(b) < p[:, j])
            go_on = np.where(click[:, j], cfg.cascade_click, cfg.cascade_skip)
            reading = reading & (rng.random(b) < go_on)
        return examined, click
    odds = theta[None, :] * p / np.maximum(1.0 - p, 1e-12)
    prob = odds / (1.0 + odds.sum(axis=1, keepdims=True))
    cdf = np.cumsum(prob, axis=1)
    u = rng.random(b)
    choice = (cdf < u[:, None]).sum(axis=1)  # k means "no click"
    click = np.zeros((b, k), dtype=bool)
    hit = choice < k
    click[np.flatnonzero(hit), choice[hit]] = True
    return np.ones((b, k), dtype=bool), click


def calibrate(
    world: World,
    cfg: BehaviorConfig,
    targets: FunnelTargets | None = None,
    n: int = 20_000,
    seed: int = 0,
) -> BehaviorConfig:
    """Set the three intercepts so the average rates match `targets` on this world.

    Attraction is matched on uniformly random (shopper, item) pairs. The two funnel rates are matched
    on the same pairs weighted by their attraction, which approximates "among clicks".
    """
    targets = targets or FunnelTargets()
    rng = np.random.default_rng(seed)
    users = world.sample_users(n, rng, cold_share=0.1, taste_noise=cfg.taste_noise)
    items = rng.integers(0, world.n_items, size=(n, 1))
    base = replace(cfg, intercept=0.0, cart_intercept=0.0, purchase_intercept=0.0)
    z = attraction_logits(world, users, items, base, slate=False)[:, 0]

    def solve(logit: np.ndarray, target: float, weight: np.ndarray | None = None) -> float:
        lo, hi = -30.0, 30.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            mean = float(np.average(sigmoid(logit + mid), weights=weight))
            lo, hi = (mid, hi) if mean < target else (lo, mid)
        return 0.5 * (lo + hi)

    intercept = solve(z, targets.random_item_attraction)
    weight = sigmoid(z + intercept)
    gap = world.log_price[items[:, 0]] - users.ref_logprice
    pressure = cfg.price_scale * users.price_sens * gap
    cart_logit = cfg.cart_quality * world.item_quality[items[:, 0]] - pressure
    cart_intercept = solve(cart_logit, targets.cart_given_click, weight)
    weight_cart = weight * sigmoid(cart_logit + cart_intercept)
    purchase_intercept = solve(-0.5 * pressure, targets.purchase_given_cart, weight_cart)
    return replace(
        cfg, intercept=intercept, cart_intercept=cart_intercept, purchase_intercept=purchase_intercept
    )
