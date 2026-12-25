"""Propensities of the exploration layer, for many requests at once.

The serving distribution is defined in one place, `reco/explore/sampler.py`:

    p(i) = (1 - epsilon) * softmax(-rank_i / temperature) + epsilon / |remaining|

applied position by position without replacement. That module works on one request at a time, which
is what serving needs. Off-policy evaluation and the simulator need the same numbers for hundreds of
thousands of requests, so this module has two layers:

1. `reference_slate_propensities` and `rank_position_marginals(method="exact")` call the sampler's own
   functions (`rank_logits`, `position_probabilities`) and nothing else. They are the definition.
2. `batch_*` are array versions of the same arithmetic, for speed. They are not a second definition:
   `audit_against_sampler` compares them with `slate_log_prob` and `position_probabilities` from the
   sampler, the unit tests run that comparison on random inputs (ties and non-finite scores included),
   and every simulated log is audited on a sample of rows when it is generated.

Position marginals. The logged propensity of position j is conditional on the positions before it,
which is what the slate-level and reward-interaction estimators need. The item-position and
position-based estimators (Li et al., KDD 2018) need the marginal probability that an item lands at a
position. Because the sampler works on ranks, that marginal depends only on the item's rank when no two
candidates share a score, so one table of shape [pool, k] serves every request with the same pool
size, slate length and exploration settings.
"""

from __future__ import annotations

from functools import lru_cache
from math import comb

import numpy as np

from reco.explore.sampler import ExploreConfig, position_probabilities, rank_logits, slate_log_prob

EXACT_STATE_LIMIT = 400_000  # subsets visited by the exact marginal computation before falling back


# --------------------------------------------------------------------------------------
# reference path: the sampler's own functions
# --------------------------------------------------------------------------------------


def reference_slate_propensities(scores: np.ndarray, order: np.ndarray, cfg: ExploreConfig) -> np.ndarray:
    """Conditional probability of each chosen candidate, computed with the sampler's functions."""
    logits = rank_logits(np.asarray(scores, dtype=np.float64), cfg.temperature)
    alive = np.ones(len(logits), dtype=bool)
    out = np.empty(len(order), dtype=np.float64)
    for j, choice in enumerate(order):
        out[j] = position_probabilities(logits, alive, cfg.epsilon)[int(choice)]
        alive[int(choice)] = False
    return out


# --------------------------------------------------------------------------------------
# array path
# --------------------------------------------------------------------------------------


def dense_ranks(scores: np.ndarray) -> np.ndarray:
    """Row-wise dense rank (0 is best; equal scores share a rank; non-finite scores rank last)."""
    s = np.asarray(scores, dtype=np.float64)
    s = np.where(np.isfinite(s), s, -np.inf)
    order = np.argsort(-s, axis=1, kind="stable")
    ordered = np.take_along_axis(s, order, axis=1)
    step = np.zeros(s.shape, dtype=np.int64)
    step[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    ranks = np.empty(s.shape, dtype=np.int64)
    np.put_along_axis(ranks, order, np.cumsum(step, axis=1), axis=1)
    return ranks


def ordinal_scores(scores: np.ndarray) -> np.ndarray:
    """Replace scores by minus their ordinal rank, breaking ties by pool position.

    The result has no ties, so the rank of every candidate is unique and `rank_position_marginals`
    applies. For scores that had no ties the sampling distribution is unchanged.
    """
    s = np.asarray(scores, dtype=np.float64)
    s = np.where(np.isfinite(s), s, -np.inf)
    order = np.argsort(-s, axis=1, kind="stable")
    ranks = np.empty(s.shape, dtype=np.int64)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(s.shape[1]), s.shape), axis=1)
    return -ranks.astype(np.float64)


def has_ties(scores: np.ndarray) -> bool:
    ranks = dense_ranks(scores)
    return bool((ranks.max(axis=1) != ranks.shape[1] - 1).any())


def top_pool(scores: np.ndarray, pool: int) -> np.ndarray | None:
    """Boolean mask of each row's `pool` best candidates (ties broken by pool position), or None when
    the pool covers every candidate. This is the engine's rule: only the top of a policy's own ranking
    is eligible for the slate, so a policy gives zero probability to everything below it."""
    scores = np.asarray(scores, dtype=np.float64)
    if pool >= scores.shape[1]:
        return None
    order = np.argsort(-np.where(np.isfinite(scores), scores, -np.inf), axis=1, kind="stable")
    mask = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(mask, order[:, :pool], True, axis=1)
    return mask


def batch_rank_logits(
    scores: np.ndarray, temperature: float, eligible: np.ndarray | None = None
) -> np.ndarray:
    """-rank / temperature per row. With `eligible`, ranks are taken among the eligible candidates."""
    if eligible is not None:
        scores = np.where(eligible, np.asarray(scores, dtype=np.float64), -np.inf)
    return -dense_ranks(scores).astype(np.float64) / temperature


def batch_position_probabilities(logits: np.ndarray, alive: np.ndarray, epsilon: float) -> np.ndarray:
    """Row-wise mixture over the candidates still available; zero for used candidates."""
    n_alive = alive.sum(axis=1, keepdims=True)
    z = np.where(alive, logits, -np.inf)
    z = z - z.max(axis=1, keepdims=True)
    soft = np.where(alive, np.exp(z), 0.0)
    soft /= soft.sum(axis=1, keepdims=True)
    return (1.0 - epsilon) * soft + np.where(alive, epsilon / n_alive, 0.0)


def _start(scores: np.ndarray, eligible: np.ndarray | None) -> np.ndarray:
    return np.ones(scores.shape, dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool).copy()


def batch_sample_slates(
    scores: np.ndarray,
    k: int,
    cfg: ExploreConfig,
    rng: np.random.Generator,
    eligible: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample one ordered slate per row. Returns (order [B, k] into the pool, propensity [B, k]).

    `eligible` restricts every row to a subset of its candidates (each row must keep at least k).
    """
    scores = np.asarray(scores, dtype=np.float64)
    b, n = scores.shape
    k = min(k, n)
    logits = batch_rank_logits(scores, cfg.temperature, eligible)
    alive = _start(scores, eligible)
    order = np.empty((b, k), dtype=np.int64)
    prop = np.empty((b, k), dtype=np.float64)
    rows = np.arange(b)
    for j in range(k):
        p = batch_position_probabilities(logits, alive, cfg.epsilon)
        cdf = np.cumsum(p, axis=1)
        u = (1.0 - rng.random(b)) * cdf[:, -1]  # in (0, total], so a used candidate is never hit
        choice = np.minimum((cdf < u[:, None]).sum(axis=1), n - 1)
        order[:, j] = choice
        prop[:, j] = p[rows, choice]
        alive[rows, choice] = False
    return order, prop


def batch_slate_propensities(
    scores: np.ndarray,
    order: np.ndarray,
    cfg: ExploreConfig,
    full: bool = False,
    eligible: np.ndarray | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Conditional probability of each logged choice under the policy that has these scores.

    A logged item outside the policy's eligible set has probability zero, and so has every position
    after it (the policy could not have produced that prefix). With `full=True` also returns the whole
    conditional distribution at every position given the logged prefix, shape [B, k, pool] (zero for
    candidates already used or not eligible).
    """
    scores = np.asarray(scores, dtype=np.float64)
    order = np.asarray(order, dtype=np.int64)
    b, n = scores.shape
    k = order.shape[1]
    logits = batch_rank_logits(scores, cfg.temperature, eligible)
    alive = _start(scores, eligible)
    possible = np.ones(b, dtype=bool)
    prop = np.zeros((b, k), dtype=np.float64)
    dist = np.zeros((b, k, n), dtype=np.float64) if full else None
    rows = np.arange(b)
    for j in range(k):
        if not alive.any(axis=1).all():
            raise ValueError("a row has fewer eligible candidates than slate positions")
        p = batch_position_probabilities(logits, alive, cfg.epsilon)
        if dist is not None:
            dist[:, j, :] = p
        prop[:, j] = np.where(possible, p[rows, order[:, j]], 0.0)
        possible &= alive[rows, order[:, j]]
        alive[rows, order[:, j]] = False
    return (prop, dist) if dist is not None else prop


def first_position_distribution(
    scores: np.ndarray, cfg: ExploreConfig, eligible: np.ndarray | None = None
) -> np.ndarray:
    """The distribution over the pool for a one-item slate, [B, pool]."""
    scores = np.asarray(scores, dtype=np.float64)
    logits = batch_rank_logits(scores, cfg.temperature, eligible)
    return batch_position_probabilities(logits, _start(scores, eligible), cfg.epsilon)


def audit_against_sampler(
    scores: np.ndarray,
    order: np.ndarray,
    propensity: np.ndarray,
    cfg: ExploreConfig,
    n_check: int = 256,
    seed: int = 0,
    tol: float = 1e-9,
    eligible: np.ndarray | None = None,
) -> float:
    """Compare logged propensities with `reco.explore.sampler` on a sample of rows.

    The sampler is given exactly what the engine gives it: the scores of the eligible pool. Returns
    the largest absolute difference (slate log-probability and per-position probability) and raises
    if it exceeds `tol`.
    """
    n = len(scores)
    rows = np.arange(n) if n <= n_check else np.random.default_rng(seed).choice(n, n_check, replace=False)
    worst = 0.0
    for i in rows:
        if eligible is None:
            pool_scores, pool_order = scores[i], order[i]
        else:
            keep = np.flatnonzero(eligible[i])
            pool_scores, pool_order = scores[i][keep], np.searchsorted(keep, order[i])
        expected = slate_log_prob(pool_scores, pool_order, cfg)
        worst = max(worst, abs(expected - float(np.log(propensity[i]).sum())))
        ref = reference_slate_propensities(pool_scores, pool_order, cfg)
        worst = max(worst, float(np.abs(ref - propensity[i]).max()))
    if worst > tol:
        raise AssertionError(f"logged propensities disagree with reco.explore.sampler by {worst:.3e}")
    return worst


# --------------------------------------------------------------------------------------
# position marginals
# --------------------------------------------------------------------------------------


def _exact_marginals(n: int, k: int, cfg: ExploreConfig) -> np.ndarray:
    """P(rank r is placed at position j), by summing over the sets of ranks already placed.

    Uses the sampler's `rank_logits` and `position_probabilities` directly. The number of sets visited
    is sum_{j<k} C(n, j).
    """
    logits = rank_logits(-np.arange(n, dtype=np.float64), cfg.temperature)
    table = np.zeros((n, k), dtype=np.float64)
    level: dict[int, float] = {0: 1.0}
    for j in range(k):
        nxt: dict[int, float] = {}
        for mask, mass in level.items():
            alive = np.array([((mask >> r) & 1) == 0 for r in range(n)], dtype=bool)
            p = position_probabilities(logits, alive, cfg.epsilon)
            table[:, j] += mass * p
            if j + 1 < k:
                for r in np.flatnonzero(alive):
                    key = mask | (1 << int(r))
                    nxt[key] = nxt.get(key, 0.0) + mass * float(p[r])
        level = nxt
    return table


def _mc_marginals(n: int, k: int, cfg: ExploreConfig, n_samples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    table = np.zeros((n, k), dtype=np.float64)
    scores = -np.arange(n, dtype=np.float64)[None, :]
    done = 0
    while done < n_samples:
        b = min(50_000, n_samples - done)
        order, _ = batch_sample_slates(np.broadcast_to(scores, (b, n)), k, cfg, rng)
        for j in range(k):
            table[:, j] += np.bincount(order[:, j], minlength=n)
        done += b
    return table / n_samples


@lru_cache(maxsize=64)
def _marginals_cached(
    n: int, k: int, temperature: float, epsilon: float, method: str, n_samples: int, seed: int
):
    cfg = ExploreConfig(temperature=temperature, epsilon=epsilon)
    states = sum(comb(n, j) for j in range(k))
    if method == "exact" or (method == "auto" and states <= EXACT_STATE_LIMIT):
        return _exact_marginals(n, k, cfg), "exact"
    return _mc_marginals(n, k, cfg, n_samples, seed), f"monte carlo ({n_samples} slates)"


def rank_position_marginals(
    n: int, k: int, cfg: ExploreConfig, method: str = "auto", n_samples: int = 2_000_000, seed: int = 0
) -> np.ndarray:
    """Table [n, k]: probability that the candidate of rank r (0 is best) is shown at position j.

    Valid when the pool has no tied scores (see `ordinal_scores`). `method="exact"` is exact;
    "auto" switches to Monte Carlo when the exact sum would visit more than EXACT_STATE_LIMIT sets,
    in which case the marginals carry sampling error and the estimators that use them are no longer
    exactly unbiased.
    """
    table, _ = _marginals_cached(
        int(n), int(min(k, n)), float(cfg.temperature), float(cfg.epsilon), method, int(n_samples), int(seed)
    )
    return table


def marginal_method(n: int, k: int, cfg: ExploreConfig, method: str = "auto") -> str:
    states = sum(comb(int(n), j) for j in range(int(min(k, n))))
    return (
        "exact" if method == "exact" or (method == "auto" and states <= EXACT_STATE_LIMIT) else "monte carlo"
    )


def logged_item_marginals(
    scores: np.ndarray, order: np.ndarray, cfg: ExploreConfig, eligible: np.ndarray | None = None, **kw
) -> np.ndarray:
    """For each logged (row, position): the chosen item's probability of being shown at every position.

    Returns [B, k, k]; entry [i, j, j2] is P(the item logged at position j is shown at position j2)
    under the policy that has these scores. The diagonal j == j2 is the item-position marginal. An
    item outside the policy's eligible set has probability zero everywhere.
    """
    scores = np.asarray(scores, dtype=np.float64)
    order = np.asarray(order, dtype=np.int64)
    if has_ties(scores):
        raise ValueError("position marginals need tie-free scores; pass them through ordinal_scores first")
    if eligible is None:
        pool = scores.shape[1]
    else:
        sizes = np.asarray(eligible).sum(axis=1)
        if (sizes != sizes[0]).any():
            raise ValueError("every row must have the same number of eligible candidates")
        pool = int(sizes[0])
        scores = np.where(eligible, scores, -np.inf)
    k = order.shape[1]
    table = np.zeros((scores.shape[1] + 1, k), dtype=np.float64)
    table[:pool] = rank_position_marginals(pool, k, cfg, **kw)
    ranks = np.take_along_axis(dense_ranks(scores), order, axis=1)
    return table[np.minimum(ranks, scores.shape[1])]
