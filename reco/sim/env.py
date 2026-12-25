"""The slate environment: a batch of simulated shoppers, stepped together. SIMULATED DATA.

The API follows Gymnasium (`reset` returns an observation; `step` returns observation, reward,
terminated, truncated, info) but every array has a leading batch dimension, one row per shopper, and
this module does not import gymnasium. `reco.sim.gym_env` wraps one shopper as a `gymnasium.Env`.

    env = SlateEnv(world, behavior, n_users=1024, slate_size=5, n_candidates=20, horizon=10)
    obs = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(slates)     # slates: item ids, [B, K]

Observation (what a policy may use)
    history      [B, H] item ids, oldest first, -1 padded on the left; grows with clicks
    hist_len     [B]
    candidates   [B, M] item ids this request may choose from (no repeats, nothing from the history)
    active       [B] False once the shopper has left
    t            steps taken in this episode

Session dynamics. Each shopper starts with a patience budget. A step costs `step_cost`, plus
`boredom_cost` times the share of the slate that repeats categories the shopper has already been shown
a lot of, minus `click_gain` per click. The shopper leaves when patience runs out. Showing more of the
same also lowers attraction (`satiation`). So a policy that maximises the next click by repeating
itself shortens the session, and long-horizon reward differs from next-click reward.

With `horizon=1` every reset is a fresh request from a fresh shopper, which is the contextual-bandit
setting used for off-policy evaluation and for the bandits.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from reco.sim import behavior as bh
from reco.sim.behavior import BehaviorConfig, RewardSpec
from reco.sim.world import PublicItems, Users, World

Observation = dict[str, Any]


class CandidateSource(Protocol):
    def __call__(self, history: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray: ...


def _mark_duplicates(cand: np.ndarray) -> np.ndarray:
    order = np.argsort(cand, axis=1, kind="stable")
    ordered = np.take_along_axis(cand, order, axis=1)
    dup_sorted = np.zeros(cand.shape, dtype=bool)
    dup_sorted[:, 1:] = ordered[:, 1:] == ordered[:, :-1]
    dup = np.zeros(cand.shape, dtype=bool)
    np.put_along_axis(dup, order, dup_sorted, axis=1)
    return dup


class MixedCandidates:
    """Candidate sets built from observable data only: popular items of the categories in the
    shopper's history, globally popular items, and uniformly random items.

    It plays the part of a retrieval stage. It never reads the latent factors, so the pool contains
    good and bad items in proportions a policy has to sort out.
    """

    def __init__(
        self,
        items: PublicItems,
        shares: tuple[float, float, float] = (0.5, 0.3, 0.2),
        top_per_category: int = 150,
        top_global: int = 600,
    ) -> None:
        self.n_items = items.n_items
        self.cat_l1 = items.cat_l1
        self.shares = shares
        by_pop = np.argsort(-items.pop, kind="stable")
        self.top_global = by_pop[: min(top_global, self.n_items)]
        depth = min(top_per_category, self.n_items)
        self.top_by_l1 = np.empty((items.n_l1, depth), dtype=np.int64)
        for g in range(items.n_l1):
            members = by_pop[items.cat_l1[by_pop] == g][:depth]
            fill = self.top_global[np.arange(depth - len(members)) % len(self.top_global)]
            self.top_by_l1[g] = np.concatenate([members, fill])

    def __call__(self, history: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
        if n > self.n_items // 2:
            raise ValueError("candidate sets larger than half the catalog are not supported")
        b, h = history.shape
        n_aff = round(n * self.shares[0])
        n_pop = round(n * self.shares[1])
        n_rand = n - n_aff - n_pop
        valid = history >= 0
        has_hist = valid.any(axis=1)
        # a random valid history position per affinity slot (valid entries are right-aligned)
        length = valid.sum(axis=1)
        pick = h - 1 - np.floor(rng.random((b, n_aff)) * np.maximum(length, 1)[:, None]).astype(np.int64)
        seed_item = np.take_along_axis(history, pick, axis=1)
        depth = self.top_by_l1.shape[1]
        slot = np.floor(depth * rng.random((b, n_aff)) ** 2).astype(np.int64)  # skewed to the head
        aff = self.top_by_l1[self.cat_l1[np.where(seed_item >= 0, seed_item, 0)], slot]
        g_slot = np.floor(len(self.top_global) * rng.random((b, n_aff)) ** 2).astype(np.int64)
        aff = np.where(has_hist[:, None], aff, self.top_global[g_slot])
        p_slot = np.floor(len(self.top_global) * rng.random((b, n_pop)) ** 2).astype(np.int64)
        cand = np.concatenate(
            [aff, self.top_global[p_slot], rng.integers(0, self.n_items, size=(b, n_rand))], axis=1
        )
        for _ in range(200):
            bad = _mark_duplicates(cand) | (cand[:, :, None] == history[:, None, :]).any(axis=2)
            if not bad.any():
                return cand
            cand[bad] = rng.integers(0, self.n_items, size=int(bad.sum()))
        raise RuntimeError("could not build duplicate-free candidate sets; the catalog is too small")


class SlateEnv:
    simulated = True

    def __init__(
        self,
        world: World,
        behavior: BehaviorConfig | None = None,
        *,
        n_users: int = 1024,
        slate_size: int = 5,
        n_candidates: int = 20,
        horizon: int = 1,
        reward: RewardSpec | None = None,
        cold_share: float = 0.1,
        candidates: CandidateSource | None = None,
        seed: int = 0,
        time: float = 0.0,
        variant: str = "custom",
    ) -> None:
        self.world = world
        self.behavior = behavior or BehaviorConfig()
        self.n_users = int(n_users)
        self.slate_size = int(slate_size)
        self.n_candidates = int(n_candidates)
        self.horizon = int(horizon)
        self.reward = reward or RewardSpec()
        self.cold_share = float(cold_share)
        self.candidates = candidates or MixedCandidates(world.public)
        self.time = float(time)
        self.variant = variant
        self.rng = np.random.default_rng(seed)
        self.users: Users | None = None
        self.t = 0
        self._exposure: np.ndarray | None = None
        self._patience: np.ndarray | None = None
        self._active: np.ndarray | None = None
        self._cand: np.ndarray | None = None

    # ------------------------------------------------------------------ episode control
    def reset(
        self, seed: int | None = None, n_users: int | None = None, cold_share: float | None = None
    ) -> Observation:
        """Start a new episode with fresh shoppers. A seed restarts the random stream."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if n_users is not None:
            self.n_users = int(n_users)
        share = self.cold_share if cold_share is None else cold_share
        self.users = self.world.sample_users(self.n_users, self.rng, share, self.behavior.taste_noise)
        self.t = 0
        self._exposure = np.zeros((self.n_users, self.world.n_l1), dtype=np.float32)
        self._patience = self.users.patience.astype(np.float64).copy()
        self._active = np.ones(self.n_users, dtype=bool)
        self._cand = self.candidates(self.users.history, self.n_candidates, self.rng)
        return self.observe()

    def observe(self) -> Observation:
        assert self.users is not None, "call reset() first"
        return {
            "history": self.users.history.copy(),
            "hist_len": self.users.hist_len.copy(),
            "candidates": self._cand.copy(),
            "active": self._active.copy(),
            "t": self.t,
        }

    def _check(self, slates: np.ndarray) -> np.ndarray:
        assert self.users is not None, "call reset() first"
        slates = np.asarray(slates, dtype=np.int64)
        if slates.ndim != 2 or len(slates) != self.n_users:
            raise ValueError(f"slates must be [n_users, K]; got {slates.shape}")
        if slates.min() < 0 or slates.max() >= self.world.n_items:
            raise ValueError("slate holds an item id outside the catalog")
        if slates.shape[1] > 1 and _mark_duplicates(slates).any():
            raise ValueError("a slate repeats an item")
        return slates

    def step(
        self, slates: np.ndarray
    ) -> tuple[Observation, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        slates = self._check(slates)
        users, cfg, world = self.users, self.behavior, self.world
        was_active = self._active.copy()
        k = slates.shape[1]
        attraction = bh.sigmoid(bh.attraction_logits(world, users, slates, cfg, self._exposure, self.time))
        examined, click = bh.sample_clicks(attraction, cfg, self.rng)
        p_cart, p_purchase = bh.funnel_probabilities(world, users, slates, cfg)
        cart = click & (self.rng.random(click.shape) < p_cart)
        purchase = cart & (self.rng.random(click.shape) < p_purchase)
        for arr in (examined, click, cart, purchase):
            arr[~was_active] = False
        price = world.item_price[slates].astype(np.float64)
        spec = self.reward
        reward_pos = click * spec.click + cart * spec.cart + purchase * (spec.purchase + spec.revenue * price)

        # session dynamics
        rows = np.arange(self.n_users)[:, None]
        l1 = world.item_cat_l1[slates]
        bored = np.minimum(self._exposure[rows, l1] / (2.0 * k), 1.0).mean(axis=1)
        self._patience -= cfg.step_cost + cfg.boredom_cost * bored - cfg.click_gain * click.sum(axis=1)
        np.add.at(self._exposure, (np.broadcast_to(rows, l1.shape)[was_active], l1[was_active]), 1.0)
        h = users.history.shape[1]
        for j in range(k):
            hit = np.flatnonzero(click[:, j])
            if len(hit):
                users.history[hit, :-1] = users.history[hit, 1:]
                users.history[hit, -1] = slates[hit, j]
                users.hist_len[hit] = np.minimum(users.hist_len[hit] + 1, h)
        self.t += 1
        terminated = was_active & (self._patience <= 0.0)
        truncated = was_active & ~terminated & (self.t >= self.horizon)
        self._active = was_active & ~terminated & ~truncated
        self._cand = self.candidates(users.history, self.n_candidates, self.rng)
        info = {
            "examined": examined,
            "click": click,
            "cart": cart,
            "purchase": purchase,
            "revenue": purchase * price,
            "position_reward": reward_pos,
            "was_active": was_active,
        }
        return self.observe(), reward_pos.sum(axis=1), terminated, truncated, info

    # ------------------------------------------------------------------ ground truth (never shown to a policy)
    def expected_position_rewards(self, slates: np.ndarray) -> np.ndarray:
        """Exact expected reward of each position of these slates in the current state, [B, K]."""
        slates = self._check(slates)
        out = bh.expected_position_rewards(
            self.world, self.users, slates, self.behavior, self.reward, self._exposure, self.time
        )
        return out * self._active[:, None]

    def expected_reward(self, slates: np.ndarray) -> np.ndarray:
        return self.expected_position_rewards(slates).sum(axis=1)

    def true_attraction(self, items: np.ndarray | None = None) -> np.ndarray:
        """Attraction probability of each candidate (or of `items`), ignoring slate effects. Privileged:
        used for regret and for the labelled oracle policy, never by an ordinary policy."""
        items = self._cand if items is None else np.asarray(items, dtype=np.int64)
        z = bh.attraction_logits(
            self.world, self.users, items, self.behavior, self._exposure, self.time, slate=False
        )
        return bh.sigmoid(z)

    def true_single_item_reward(self, items: np.ndarray | None = None) -> np.ndarray:
        """Expected reward of showing each candidate alone in the first position, [B, M]. Privileged."""
        items = self._cand if items is None else np.asarray(items, dtype=np.int64)
        values = bh.position_values(self.world, self.users, items, self.behavior, self.reward)
        return self.true_attraction(items) * values
