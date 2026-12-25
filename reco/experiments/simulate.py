"""SIMULATED DATA. A small traffic simulator in which the truth is known.

It exists to check the experimentation code, not to predict shoppers: an A/A test must reject at its
nominal rate, a planted lift must be found with the power theory says, an examination curve that
was put in must come back out. Every number produced from this module is labelled as simulated.

Three generators, all vectorised over replications:

    simulate_users        visitors with their own click propensity and activity, a pre-period and an
                          experiment period (A/B analysis, ratio metrics, CUPED)
    conversion_stream     cumulative conversions of two arms at a schedule of looks (peeking)
    simulate_rankers      two rankers of different quality over the same candidates, shown either as
                          separate lists (A/B) or as one team-draft interleaved list
    simulate_swap_log     a ranked list under the position-based click model with adjacent-swap
                          interventions and a known examination curve
    simulate_personal_log a personalised ranker over a catalog, slates drawn by the store's exploration
                          rule, the same click model: what a position-bias model must learn from

This is separate from `reco.sim` (the shopper simulator behind bandits and off-policy evaluation):
the experimentation platform must not depend on that package, and needs far less.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from reco.experiments.interleaving import team_draft_batch
from reco.explore.sampler import ExploreConfig

# ------------------------------------------------------------------ visitors of an A/B test


@dataclass
class UserTraffic:
    """One arm: arrays of shape [reps, n]."""

    impressions: np.ndarray
    clicks: np.ndarray
    pre_impressions: np.ndarray
    pre_clicks: np.ndarray


@dataclass(frozen=True)
class UserModel:
    base_ctr: float = 0.05  # mean click probability per impression
    concentration: float = 20.0  # Beta concentration of the per-visitor propensity (smaller = more unequal)
    mean_impressions: float = 6.0  # mean of the visitor's impression rate during the experiment
    dispersion: float = 1.0  # Gamma shape of that rate (smaller = heavier users)
    pre_scale: float = 1.0  # length of the pre-period relative to the experiment


def simulate_users(
    rng: np.random.Generator, reps: int, n: int, lift: float = 0.0, model: UserModel | None = None
) -> UserTraffic:
    """Visitors differ in how often they come (Gamma-Poisson) and in how readily they click (Beta).
    Both traits persist from the pre-period into the experiment, which is what makes impressions of
    one visitor correlated and the pre-period a useful covariate. `lift` multiplies the click
    probability of every impression (pass it for the treatment arm)."""
    model = model or UserModel()
    shape = (reps, n)
    a = model.base_ctr * model.concentration
    propensity = rng.beta(a, model.concentration - a, shape)
    rate = rng.gamma(model.dispersion, model.mean_impressions / model.dispersion, shape)
    impressions = 1 + rng.poisson(rate)
    pre_impressions = rng.poisson(rate * model.pre_scale)
    pre_clicks = rng.binomial(pre_impressions, propensity)
    clicks = rng.binomial(impressions, np.minimum(propensity * (1.0 + lift), 1.0))
    return UserTraffic(impressions, clicks, pre_impressions, pre_clicks)


# ------------------------------------------------------------------ a stream that is looked at repeatedly


def conversion_stream(
    rng: np.random.Generator, reps: int, looks: int, per_look: int, p_control: float, p_treatment: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(visitors per arm at each look [looks], cumulative conversions of control [reps, looks], of
    treatment [reps, looks]). Each look adds `per_look` visitors to each arm."""
    n = per_look * np.arange(1, looks + 1)
    conv_c = np.cumsum(rng.binomial(per_look, p_control, (reps, looks)), axis=1)
    conv_t = np.cumsum(rng.binomial(per_look, p_treatment, (reps, looks)), axis=1)
    return n, conv_c, conv_t


# ------------------------------------------------------------------ two rankers


@dataclass(frozen=True)
class RankerWorld:
    """Each visitor has `m` candidates with an attractiveness (click probability when examined) drawn
    from Beta(rel_alpha, rel_beta). A ranker sees the attractiveness through noise and shows its top
    `k`. A smaller noise is a better ranker. Clicks follow the position-based model with examination
    k^(-eta), times a per-visitor engagement multiplier with mean 1: some visitors click a lot and
    many hardly ever, which is the between-visitor variance an A/B test has to average away."""

    m: int = 10
    k: int = 5
    noise_a: float = 0.30
    noise_b: float = 0.22
    eta: float = 1.0
    rel_alpha: float = 1.0
    rel_beta: float = 4.0
    engagement_shape: float | None = 0.5  # Gamma shape of a per-visitor click multiplier; None = all alike

    @property
    def examination(self) -> np.ndarray:
        return np.arange(1, self.k + 1, dtype=np.float64) ** (-self.eta)


@dataclass
class RankerTraffic:
    clicks_a: np.ndarray  # [n] clicks if the visitor is shown ranker A's list
    clicks_b: np.ndarray  # [n] clicks if shown ranker B's list
    h_a: np.ndarray  # [n] clicks credited to team A in the interleaved list
    h_b: np.ndarray
    expected_a: float = field(default=0.0)  # mean examination-weighted attractiveness of A's list
    expected_b: float = field(default=0.0)


def simulate_rankers(rng: np.random.Generator, n: int, world: RankerWorld) -> RankerTraffic:
    """One impression per visitor, three ways: A's list, B's list, and the interleaved list. The A/B
    test uses the first two (each visitor sees only the list of their arm); interleaving uses the
    third. `expected_*` are the exact expected clicks of the lists that were drawn."""
    m, k = world.m, world.k
    rows = np.arange(n)[:, None]
    rel = rng.beta(world.rel_alpha, world.rel_beta, (n, m))
    rank_a = np.argsort(-(rel + world.noise_a * rng.standard_normal((n, m))), axis=1)
    rank_b = np.argsort(-(rel + world.noise_b * rng.standard_normal((n, m))), axis=1)
    exam = world.examination
    if world.engagement_shape is not None:
        shape = world.engagement_shape
        exam = exam * rng.gamma(shape, 1.0 / shape, (n, 1))  # [n, k]; probabilities above 1 just click
    p_a = np.minimum(exam * rel[rows, rank_a[:, :k]], 1.0)
    p_b = np.minimum(exam * rel[rows, rank_b[:, :k]], 1.0)
    clicks_a = (rng.random((n, k)) < p_a).sum(axis=1)
    clicks_b = (rng.random((n, k)) < p_b).sum(axis=1)
    items, team = team_draft_batch(rank_a, rank_b, k, rng)
    clicked = rng.random((n, k)) < exam * rel[rows, items]
    return RankerTraffic(
        clicks_a=clicks_a,
        clicks_b=clicks_b,
        h_a=(clicked & (team == 0)).sum(axis=1),
        h_b=(clicked & (team == 1)).sum(axis=1),
        expected_a=float(p_a.sum(axis=1).mean()),
        expected_b=float(p_b.sum(axis=1).mean()),
    )


# ------------------------------------------------------------------ position bias


@dataclass
class SwapLog:
    designated: np.ndarray  # [n] bool
    pair: np.ndarray  # [n] upper position of the drawn pair (meaningful where designated)
    swapped: np.ndarray  # [n] bool
    clicks: np.ndarray  # [n, k] bool, by displayed position
    examination: np.ndarray  # [k] the truth, p_1 = 1
    relevance: np.ndarray  # [k] mean attractiveness by drawn position (shows the confounding)


def simulate_swap_log(
    rng: np.random.Generator,
    n: int,
    k: int = 8,
    eta: float = 1.0,
    rate: float = 0.1,
    top_k: int = 8,
    swap_prob: float = 0.5,
    rank_noise: float = 0.15,
    examination: np.ndarray | None = None,
) -> SwapLog:
    """A ranker orders k items by noisy attractiveness, so better items sit higher (the confounding).
    A share `rate` of impressions is designated; one adjacent pair among the first `top_k` positions
    is drawn uniformly and swapped with probability `swap_prob`. Clicks: P = examination[position] *
    attractiveness."""
    exam = (
        np.arange(1, k + 1, dtype=np.float64) ** (-eta)
        if examination is None
        else np.asarray(examination, dtype=np.float64)
    )
    rel = rng.beta(1.0, 3.0, (n, k)).astype(np.float32)
    order = np.argsort(-(rel + rank_noise * rng.standard_normal((n, k), dtype=np.float32)), axis=1)
    rel = np.take_along_axis(rel, order, axis=1)  # attractiveness by drawn position
    mean_rel = rel.mean(axis=0)
    designated = rng.random(n) < rate
    pair = rng.integers(0, min(top_k, k) - 1, n)
    swapped = designated & (rng.random(n) < swap_prob)
    idx = np.flatnonzero(swapped)
    upper, lower = rel[idx, pair[idx]].copy(), rel[idx, pair[idx] + 1].copy()
    rel[idx, pair[idx]], rel[idx, pair[idx] + 1] = lower, upper
    clicks = rng.random((n, k), dtype=np.float32) < exam.astype(np.float32) * rel
    return SwapLog(designated, pair, swapped, clicks, exam, mean_rel.astype(np.float64))


# ------------------------------------------------------------------ a personalised ranker's log


@dataclass
class PersonalLog:
    item: np.ndarray  # [n, k] catalog item shown at each position
    features: np.ndarray  # [n, k, 2] what the ranker knew of each shown item: its quality, the taste it saw
    clicks: np.ndarray  # [n, k] bool, by displayed position
    relevance: np.ndarray  # [n, k] the truth: click probability of the shown item when examined
    designated: np.ndarray  # [n] bool
    pair: np.ndarray  # [n] upper position of the drawn pair (meaningful where designated)
    swapped: np.ndarray  # [n] bool
    examination: np.ndarray  # [k] the truth, p_1 = 1
    n_items: int


def draw_orders(
    rng: np.random.Generator, scores: np.ndarray, k: int, explore: ExploreConfig | None
) -> np.ndarray:
    """Slates for many requests at once: [n, m] scores to [n, k] candidate indices in slate order.

    With `explore` it is the rule of `reco.explore.sampler.sample_slate`, position by position
    without replacement: (1 - epsilon) * softmax(-rank / temperature) + epsilon / remaining. With
    None the slate is the top k by score. The store never serves that (the exploration layer always
    applies); it is here as the case a method must not be trusted on.
    """
    scores = np.asarray(scores, dtype=np.float64)
    n, m = scores.shape
    k = min(k, m)
    best_first = np.argsort(-scores, axis=1, kind="stable")
    if explore is None:
        return best_first[:, :k]
    rank = np.empty((n, m), dtype=np.int64)
    np.put_along_axis(rank, best_first, np.broadcast_to(np.arange(m), (n, m)), axis=1)
    weight = np.exp(-rank / explore.temperature)
    alive = np.ones((n, m), dtype=bool)
    rows = np.arange(n)
    out = np.empty((n, k), dtype=np.int64)
    for j in range(k):
        soft = np.where(alive, weight, 0.0)
        soft /= soft.sum(axis=1, keepdims=True)
        p = (1.0 - explore.epsilon) * soft + alive * (explore.epsilon / (m - j))
        cdf = np.cumsum(p, axis=1)
        u = (1.0 - rng.random(n)) * cdf[:, -1]  # in (0, total], so a used candidate is never hit
        choice = np.minimum((cdf < u[:, None]).sum(axis=1), m - 1)
        out[:, j] = choice
        alive[rows, choice] = False
    return out


def simulate_personal_log(
    rng: np.random.Generator,
    n: int,
    k: int = 8,
    candidates: int = 24,
    n_items: int = 2000,
    eta: float = 1.0,
    explore: ExploreConfig | None = None,
    rate: float = 0.1,
    swap_prob: float = 0.5,
    quality_sd: float = 1.0,
    taste_sd: float = 1.0,
    view_noise: float = 0.5,
    base: float = -1.5,
) -> PersonalLog:
    """A personalised recommender's impression log with a known examination curve.

    An item is as attractive to a shopper as its own quality plus that shopper's taste for it:

        relevance = sigmoid(base + quality[item] + taste[shopper, item])

    The ranker knows the quality and sees the taste with noise; its score is their sum. So an item
    sits higher for the shoppers who like it more, which is the point of personalising and the
    reason an item's identity is not enough to explain its clicks. Each request has `candidates`
    distinct items; the slate of `k` is drawn from them by `draw_orders`. On a share `rate` of the
    impressions one adjacent pair is drawn uniformly and its two items trade places with
    probability `swap_prob`, as on the store. Clicks: P = examination[position] * relevance.
    """
    if candidates * 2 > n_items:
        raise ValueError("the catalog must hold at least twice the candidates of a request")
    exam = np.arange(1, k + 1, dtype=np.float64) ** (-eta)
    quality = quality_sd * rng.standard_normal(n_items)
    # distinct items per request: a random start and positive steps that sum to less than the catalog
    steps = rng.integers(1, n_items // candidates, (n, candidates))
    cand = (rng.integers(0, n_items, n)[:, None] + np.cumsum(steps, axis=1)) % n_items
    taste = taste_sd * rng.standard_normal((n, candidates))
    seen = taste + view_noise * rng.standard_normal((n, candidates))
    order = draw_orders(rng, quality[cand] + seen, k, explore)
    item = np.take_along_axis(cand, order, axis=1)
    rel = 1.0 / (1.0 + np.exp(-(base + quality[item] + np.take_along_axis(taste, order, axis=1))))
    feats = np.stack([quality[item], np.take_along_axis(seen, order, axis=1)], axis=2)
    designated = rng.random(n) < rate
    pair = rng.integers(0, k - 1, n)
    swapped = designated & (rng.random(n) < swap_prob)
    idx = np.flatnonzero(swapped)
    for arr in (item, rel, feats):
        upper = arr[idx, pair[idx]].copy()
        arr[idx, pair[idx]] = arr[idx, pair[idx] + 1]
        arr[idx, pair[idx] + 1] = upper
    clicks = rng.random((n, k)) < exam * rel
    return PersonalLog(
        item=item.astype(np.int32),
        features=feats.astype(np.float32),
        clicks=clicks,
        relevance=rel,
        designated=designated,
        pair=pair,
        swapped=swapped,
        examination=exam,
        n_items=n_items,
    )
