"""The exploration layer: every slate is sampled, and the probability of each choice is recorded.

A slate is filled position by position, without replacement. At each position the next item is drawn
from a mixture over the candidates that are still available:

    p(i) = (1 - epsilon) * softmax(-rank_i / temperature) + epsilon / |remaining|

`rank_i` is the candidate's rank by score (0 is best; equal scores share a rank). Working on ranks
rather than raw scores makes the amount of exploration the same for every model, whatever the scale
or shape of its scores: with temperature 1.2 the best remaining candidate is about 1.5 times as
likely as the next. Candidates with equal scores are equally likely, so a model with no evidence
(all scores equal) explores uniformly.

The softmax part is a Plackett-Luce model. The uniform part is a floor: every remaining candidate has
probability of at least epsilon / |remaining| at every position, which is the support that off-policy
evaluation needs.

What is logged for position j is the conditional probability of the chosen item given the positions
before it. The probability of the whole ordered slate is the product of those numbers. Both are exact;
nothing is estimated after the fact.

No policy may be deterministic: `ExploreConfig` refuses epsilon below MIN_EPSILON and a temperature
that is not positive.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

MIN_EPSILON = 0.005
MIN_TEMPERATURE = 0.05


@dataclass(frozen=True)
class ExploreConfig:
    temperature: float = 1.2  # in ranks: larger means flatter
    epsilon: float = 0.02  # weight of the uniform floor
    pool: int = 60  # how many top candidates are eligible for the slate
    pool_per_slot: float = 4.0  # the pool is at least this many candidates per slot

    def __post_init__(self) -> None:
        if not (MIN_EPSILON <= self.epsilon <= 1.0):
            raise ValueError(f"epsilon must be in [{MIN_EPSILON}, 1]; a deterministic policy is never served")
        if self.temperature < MIN_TEMPERATURE:
            raise ValueError(f"temperature must be at least {MIN_TEMPERATURE}")
        if self.pool < 2:
            raise ValueError("pool must hold at least two candidates")

    def pool_size(self, k: int, available: int) -> int:
        return int(min(available, max(self.pool, int(np.ceil(self.pool_per_slot * k)))))

    def describe(self) -> str:
        return f"Plackett-Luce on ranks, temperature {self.temperature:g}, uniform floor {self.epsilon:g}, pool {self.pool}"

    def to_json(self) -> dict[str, float]:
        return asdict(self)


@dataclass
class SampledSlate:
    order: np.ndarray  # indices into the candidate arrays, in slate order
    propensity: np.ndarray  # conditional probability of each choice, float64
    greedy_rank: np.ndarray  # rank (0 = best score) each chosen candidate would have had without exploration
    pool_size: int

    @property
    def log_prob(self) -> float:
        return float(np.log(self.propensity).sum())


def scale_scores(scores: np.ndarray) -> np.ndarray:
    """Min-max scale to [0, 1]. A constant vector maps to all zeros (a uniform draw)."""
    s = np.asarray(scores, dtype=np.float64)
    lo, hi = float(s.min()), float(s.max())
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
        return np.zeros_like(s)
    return (s - lo) / (hi - lo)


def rank_logits(scores: np.ndarray, temperature: float) -> np.ndarray:
    """-rank / temperature, where equal scores share a rank (dense ranking, 0 is best)."""
    s = np.asarray(scores, dtype=np.float64)
    if len(s) == 0:
        return s
    s = np.where(np.isfinite(s), s, -np.inf)
    _, inverse = np.unique(-s, return_inverse=True)  # unique sorts ascending, so -s puts the best first
    return -inverse.astype(np.float64) / temperature


def position_probabilities(logits: np.ndarray, alive: np.ndarray, epsilon: float) -> np.ndarray:
    """The mixture distribution over the candidates still available. Entries for used candidates are 0."""
    n_alive = int(alive.sum())
    z = np.where(alive, logits, -np.inf)
    z = z - z[alive].max()
    soft = np.where(alive, np.exp(z), 0.0)
    soft /= soft.sum()
    return (1.0 - epsilon) * soft + np.where(alive, epsilon / n_alive, 0.0)


def sample_slate(scores: np.ndarray, k: int, cfg: ExploreConfig, rng: np.random.Generator) -> SampledSlate:
    """Sample an ordered slate of up to k items from candidates with the given scores.

    `scores` must already be restricted to the eligible pool (see `ExploreConfig.pool_size`).
    """
    scores = np.asarray(scores, dtype=np.float64)
    n = len(scores)
    k = min(k, n)
    if k == 0:
        return SampledSlate(np.empty(0, dtype=np.int64), np.empty(0), np.empty(0, dtype=np.int64), n)
    logits = rank_logits(scores, cfg.temperature)
    greedy = np.empty(n, dtype=np.int64)
    greedy[np.argsort(-scores, kind="stable")] = np.arange(n)
    alive = np.ones(n, dtype=bool)
    order = np.empty(k, dtype=np.int64)
    prop = np.empty(k, dtype=np.float64)
    for j in range(k):
        p = position_probabilities(logits, alive, cfg.epsilon)
        choice = int(rng.choice(n, p=p / p.sum()))
        order[j] = choice
        prop[j] = p[choice]
        alive[choice] = False
    return SampledSlate(order, prop, greedy[order], n)


def slate_log_prob(scores: np.ndarray, order: np.ndarray, cfg: ExploreConfig) -> float:
    """Log-probability that `sample_slate` produces exactly `order`. Used to audit logged propensities
    and by off-policy estimators that need a target policy's probability of a logged slate."""
    scores = np.asarray(scores, dtype=np.float64)
    logits = rank_logits(scores, cfg.temperature)
    alive = np.ones(len(scores), dtype=bool)
    total = 0.0
    for choice in order:
        p = position_probabilities(logits, alive, cfg.epsilon)
        total += float(np.log(p[int(choice)]))
        alive[int(choice)] = False
    return total
