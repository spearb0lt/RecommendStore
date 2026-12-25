"""B4: a bandit whose arms are whole recommender policies.

`PolicySelector` is a thin batch wrapper around the pure functions in `reco.bandits.live`, so the
simulator exercises exactly the code that runs on the live site: the same probabilities (with the
same floor), the same discounted update, the same state layout.

A batch of requests is assigned with the probabilities of the state at the start of the batch, and
the rewards of the batch are applied afterwards. That is the live site's situation too: outcomes
arrive later than decisions.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from reco.bandits import live


class PolicySelector:
    def __init__(
        self,
        arms: Sequence[str],
        algorithm: str = "thompson",
        floor: float = live.DEFAULT_FLOOR,
        discount: float = 1.0,
        gamma: float = 0.1,
        n_draws: int = 2000,
        name: str | None = None,
    ) -> None:
        self.arms = list(arms)
        self.state = live.new_state(self.arms, algorithm, gamma=gamma)
        self.floor = float(floor)
        self.discount = float(discount)
        self.n_draws = int(n_draws)
        self.name = name or (algorithm if discount == 1.0 else f"{algorithm} (discount {discount:g})")

    def probabilities(self) -> np.ndarray:
        p = live.probabilities(self.state, self.floor, self.n_draws)
        return np.array([p[a] for a in self.arms])

    def assign(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Arm index and propensity for each of n requests."""
        p = self.probabilities()
        idx = rng.choice(len(self.arms), size=n, p=p)
        return idx, p[idx]

    def update(self, arm_idx: np.ndarray, rewards: np.ndarray, propensities: np.ndarray) -> None:
        """Apply a batch. Equivalent to `live.update` once per observation in order, but the discount
        of a whole batch is applied in one step for the Thompson state (the order inside a batch is
        arbitrary anyway)."""
        arm_idx = np.asarray(arm_idx, dtype=np.int64)
        rewards = np.asarray(rewards, dtype=np.float64)
        if self.state["algorithm"] == "exp3" or len(arm_idx) <= 8:
            self.state = live.update_many(
                self.state, [self.arms[i] for i in arm_idx], rewards, propensities, self.discount
            )
            return
        state = live.decay(self.state, self.discount ** len(arm_idx))  # a copy, discounted for the batch
        # within the batch, observation i is discounted by the updates that follow it
        age = self.discount ** np.arange(len(arm_idx) - 1, -1, -1)
        for i, name in enumerate(self.arms):
            mask = arm_idx == i
            state["arms"][name]["s"] += float((rewards[mask] * age[mask]).sum())
            state["arms"][name]["f"] += float(((1.0 - rewards[mask]) * age[mask]).sum())
            state["arms"][name]["pulls"] += int(mask.sum())
        state["updates"] = int(state.get("updates", 0)) + len(arm_idx)
        self.state = state


class UniformSelector(PolicySelector):
    """An even split that never learns: the A/B test a bandit is compared with."""

    def __init__(self, arms: Sequence[str]) -> None:
        super().__init__(arms, name="uniform split")

    def probabilities(self) -> np.ndarray:
        return np.full(len(self.arms), 1.0 / len(self.arms))

    def update(self, arm_idx: np.ndarray, rewards: np.ndarray, propensities: np.ndarray) -> None:
        return None
