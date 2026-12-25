"""Policies that act in the simulator: a scorer over the candidate pool plus the exploration layer.

A `SlatePolicy` is what the storefront serves, reduced to its essentials: something scores the pool,
and `reco/explore/sampler.py`'s distribution (Plackett-Luce on ranks with a uniform floor) samples the
slate and yields the propensities. Scores are converted to tie-free ordinal ranks first
(`reco.ope.propensity.ordinal_scores`), which leaves the distribution unchanged for tie-free scores
and makes position marginals a function of rank alone.

Scorers see the observation and `World.public` only. The one exception is `NoisyOracleScorer`, which
reads the ground truth on purpose: it is a test-bench device for building policies of known quality,
it is marked `privileged`, and nothing trained with it may be presented as a recommender.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from reco.explore.sampler import ExploreConfig
from reco.ope import propensity as pp
from reco.sim.world import PublicItems

FEATURE_NAMES = (
    "bias",
    "log_popularity",
    "category_share",
    "shelf_share",
    "rating",
    "price_gap",
    "new_visitor",
    "popularity_x_new_visitor",
)


def pool_features(obs: dict[str, Any], items: PublicItems) -> np.ndarray:
    """Observable features of every candidate for every request, [B, M, F] (see FEATURE_NAMES)."""
    cand = np.asarray(obs["candidates"], dtype=np.int64)
    history = np.asarray(obs["history"], dtype=np.int64)
    valid = history >= 0
    safe = np.where(valid, history, 0)
    length = np.maximum(valid.sum(axis=1), 1)[:, None]
    log_pop = np.log1p(items.pop)
    pop_z = (log_pop - log_pop.mean()) / max(float(log_pop.std()), 1e-9)
    l1_hist = np.where(valid, items.cat_l1[safe], -1)
    leaf_hist = np.where(valid, items.cat[safe], -2)
    cat_share = (items.cat_l1[cand][:, :, None] == l1_hist[:, None, :]).sum(axis=2) / length
    shelf_share = (items.cat[cand][:, :, None] == leaf_hist[:, None, :]).sum(axis=2) / length
    log_price = np.log(np.maximum(items.price, 0.01))
    ref = (log_price[safe] * valid).sum(axis=1) / length[:, 0]
    new = ~valid.any(axis=1)
    gap = np.where(new[:, None], 0.0, log_price[cand] - ref[:, None])
    feats = np.stack(
        [
            np.ones(cand.shape),
            pop_z[cand],
            cat_share,
            shelf_share,
            items.rating[cand],
            gap,
            np.broadcast_to(new[:, None], cand.shape).astype(np.float64),
            pop_z[cand] * new[:, None],
        ],
        axis=2,
    )
    return feats.astype(np.float64)


class Scorer:
    name = "scorer"
    privileged = False

    def score(self, obs: dict[str, Any]) -> np.ndarray:
        raise NotImplementedError


class LinearScorer(Scorer):
    """A fixed linear combination of the observable pool features."""

    def __init__(self, items: PublicItems, weights: dict[str, float], name: str) -> None:
        self.items = items
        self.name = name
        self.w = np.array([weights.get(f, 0.0) for f in FEATURE_NAMES], dtype=np.float64)

    def score(self, obs: dict[str, Any]) -> np.ndarray:
        return pool_features(obs, self.items) @ self.w


def popularity_scorer(items: PublicItems) -> LinearScorer:
    return LinearScorer(items, {"log_popularity": 1.0}, "popular")


def category_scorer(items: PublicItems) -> LinearScorer:
    """Popularity inside the shopper's categories: the simulator's stand-in for `category_popular`."""
    return LinearScorer(
        items, {"category_share": 3.0, "shelf_share": 2.0, "log_popularity": 0.3, "rating": 0.2}, "category"
    )


class RandomScorer(Scorer):
    """A fixed random ranking of the catalog. With epsilon = 1 the policy is uniform whatever the scores."""

    def __init__(self, n_items: int, seed: int = 0) -> None:
        self.name = "random"
        self.table = np.random.default_rng(seed).random(n_items)

    def score(self, obs: dict[str, Any]) -> np.ndarray:
        return self.table[np.asarray(obs["candidates"], dtype=np.int64)]


class ModelScorer(Scorer):
    """A fitted recommender from the zoo, scoring the pool through its serving `score()`.

    Ties (for example the zeros of an item-to-item model that has no evidence) are broken by
    popularity, which is roughly what the engine's fallback does.
    """

    def __init__(self, model: Any, items: PublicItems, name: str | None = None, chunk: int = 256) -> None:
        self.model = model
        self.items = items
        self.name = name or getattr(model, "name", "model")
        self.chunk = chunk
        order = np.argsort(np.argsort(items.pop, kind="stable"), kind="stable")
        self.pop_rank = order / max(len(order), 1)  # in [0, 1), larger for more popular items

    def score(self, obs: dict[str, Any]) -> np.ndarray:
        from reco.models.base import HistoryBatch

        cand = np.asarray(obs["candidates"], dtype=np.int64)
        history = np.asarray(obs["history"])
        out = np.empty(cand.shape, dtype=np.float64)
        for start in range(0, len(cand), self.chunk):
            sl = slice(start, start + self.chunk)
            batch = HistoryBatch(items=[row[row >= 0].astype(np.int32) for row in history[sl]])
            full = self.model.score(batch)
            out[sl] = np.take_along_axis(np.asarray(full, dtype=np.float64), cand[sl], axis=1)
        return -pp.dense_ranks(out).astype(np.float64) + 0.5 * self.pop_rank[cand]


class NoisyOracleScorer(Scorer):
    """PRIVILEGED test-bench scorer: the true attraction logit plus Gaussian noise.

    Reads the simulator's ground truth, which no real policy can. Noise 0 is the optimal ranking by
    attraction; large noise is a random ranking. The noise is a fixed function of (seed, item), so the
    scores of a logged request can be recomputed.
    """

    privileged = True

    def __init__(self, env: Any, noise: float = 1.0, seed: int = 0) -> None:
        self.env = env
        self.noise = float(noise)
        self.name = f"oracle+noise{noise:g}"
        self.item_noise = np.random.default_rng(seed).normal(size=env.world.n_items)

    def score(self, obs: dict[str, Any]) -> np.ndarray:
        cand = np.asarray(obs["candidates"], dtype=np.int64)
        p = np.clip(self.env.true_attraction(cand), 1e-9, 1 - 1e-9)
        return np.log(p / (1 - p)) + self.noise * self.item_noise[cand]


@dataclass
class Decision:
    order: np.ndarray  # [B, K] positions in the pool
    items: np.ndarray  # [B, K] item ids
    propensity: np.ndarray  # [B, K] conditional probability of each choice
    scores: np.ndarray  # [B, M] tie-free scores the sampler used


@dataclass
class SlatePolicy:
    scorer: Scorer
    explore: ExploreConfig
    k: int
    name: str | None = None

    def __post_init__(self) -> None:
        self.name = self.name or self.scorer.name

    @property
    def privileged(self) -> bool:
        return bool(getattr(self.scorer, "privileged", False))

    def scores(self, obs: dict[str, Any]) -> np.ndarray:
        return pp.ordinal_scores(self.scorer.score(obs))

    def eligible(self, scores: np.ndarray) -> np.ndarray | None:
        """The engine's pool rule: only the top `explore.pool_size(k, M)` of this policy's own ranking
        can be shown. None when that covers the whole candidate set."""
        return pp.top_pool(scores, self.explore.pool_size(self.k, scores.shape[1]))

    def act(self, obs: dict[str, Any], rng: np.random.Generator) -> Decision:
        scores = self.scores(obs)
        order, prop = pp.batch_sample_slates(scores, self.k, self.explore, rng, self.eligible(scores))
        items = np.take_along_axis(np.asarray(obs["candidates"], dtype=np.int64), order, axis=1)
        return Decision(order, items, prop, scores)

    def propensities(self, scores: np.ndarray, order: np.ndarray, full: bool = False):
        """This policy's conditional probabilities of slates that some other policy logged, given
        this policy's own scores for those requests."""
        return pp.batch_slate_propensities(scores, order, self.explore, full, self.eligible(scores))

    def first_distribution(self, scores: np.ndarray) -> np.ndarray:
        """Distribution over the pool for the first position, [B, M]."""
        return pp.first_position_distribution(scores, self.explore, self.eligible(scores))

    def marginals(self, scores: np.ndarray, order: np.ndarray, **kw: Any) -> np.ndarray:
        """Position marginals of the logged items under this policy, [B, K, K]."""
        return pp.logged_item_marginals(scores, order, self.explore, self.eligible(scores), **kw)

    def describe(self) -> str:
        tag = " (privileged test-bench policy)" if self.privileged else ""
        return f"{self.name}: {self.explore.describe()}, {self.k} slots{tag}"


def uniform_policy(n_items: int, k: int, seed: int = 0) -> SlatePolicy:
    return SlatePolicy(RandomScorer(n_items, seed), ExploreConfig(temperature=5.0, epsilon=1.0), k, "uniform")
