"""B5: choose a discount level for each bundle impression. SIMULATED DATA; the demand curve is assumed.

The storefront prices a bundle with a fixed rule (5% off two items, 8% off three; `reco/serving/bundles.py`).
The bandit replaces the rule with a learned choice among a few discount levels.

Demand model (an assumption, not an estimate; there is no real bundle traffic to fit it to):

    P(accept | discount d, shopper) = sigmoid(base_logit + discount_slope * price_sens * d)

`price_sens` is the simulated shopper's price sensitivity. Revenue of an impression is
list price * (1 - d) if the bundle is accepted, else zero. A deeper discount sells more bundles and
earns less on each, so expected revenue has an interior maximum the bandit has to find.

`DiscountBandit` keeps a Beta posterior on the acceptance probability of each level (Thompson
sampling, Agrawal and Goyal, arXiv 1111.1797) and plays the level with the largest sampled
acceptance * (1 - d). The list price does not depend on the level, so that is the level with the
largest sampled expected revenue.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_LEVELS = (0.0, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40)


@dataclass(frozen=True)
class BundleDemand:
    base_logit: float = -2.0
    discount_slope: float = 14.0

    def accept_prob(self, discount: np.ndarray | float, price_sens: np.ndarray) -> np.ndarray:
        z = self.base_logit + self.discount_slope * np.asarray(price_sens) * np.asarray(discount)
        return 1.0 / (1.0 + np.exp(-z))

    def expected_revenue_share(self, levels: np.ndarray, price_sens: np.ndarray) -> np.ndarray:
        """Expected revenue per impression as a share of list price, for each level, averaged over
        the given shoppers."""
        levels = np.asarray(levels, dtype=np.float64)
        accept = self.accept_prob(levels[None, :], np.asarray(price_sens)[:, None])
        return (accept * (1.0 - levels[None, :])).mean(axis=0)


class DiscountBandit:
    name = "thompson"

    def __init__(self, levels: tuple[float, ...] = DEFAULT_LEVELS) -> None:
        self.levels = np.asarray(levels, dtype=np.float64)
        self.accepts = np.zeros(len(levels))
        self.offers = np.zeros(len(levels))

    def select(self, rng: np.random.Generator, n: int = 1) -> np.ndarray:
        draws = rng.beta(1.0 + self.accepts, 1.0 + self.offers - self.accepts, size=(n, len(self.levels)))
        return (draws * (1.0 - self.levels[None, :])).argmax(axis=1)

    def update(self, arms: np.ndarray, accepted: np.ndarray) -> None:
        np.add.at(self.offers, arms, 1.0)
        np.add.at(self.accepts, arms, np.asarray(accepted, dtype=np.float64))


class FixedDiscount:
    def __init__(self, level_index: int, levels: tuple[float, ...] = DEFAULT_LEVELS) -> None:
        self.index = int(level_index)
        self.name = f"fixed {100 * levels[level_index]:g}%"

    def select(self, rng: np.random.Generator, n: int = 1) -> np.ndarray:
        return np.full(n, self.index)

    def update(self, arms: np.ndarray, accepted: np.ndarray) -> None:
        return None
