"""The exploration layer: sampled slates and exact propensities."""

from __future__ import annotations

import numpy as np
import pytest

from reco.explore.sampler import (
    ExploreConfig,
    position_probabilities,
    rank_logits,
    sample_slate,
    slate_log_prob,
)


def test_a_deterministic_policy_cannot_be_configured():
    with pytest.raises(ValueError):
        ExploreConfig(epsilon=0.0)
    with pytest.raises(ValueError):
        ExploreConfig(temperature=0.0)
    with pytest.raises(ValueError):
        ExploreConfig(pool=1)


def test_slate_has_no_repeats_and_propensities_are_probabilities():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=40)
    s = sample_slate(scores, 12, ExploreConfig(), rng)
    assert len(set(s.order.tolist())) == 12
    assert np.all((s.propensity > 0) & (s.propensity <= 1))
    assert s.pool_size == 40


def test_every_remaining_candidate_keeps_the_uniform_floor():
    cfg = ExploreConfig(temperature=0.05, epsilon=0.1)
    scores = np.linspace(0, 1, 20)
    alive = np.ones(20, dtype=bool)
    p = position_probabilities(rank_logits(scores, cfg.temperature), alive, cfg.epsilon)
    assert p.sum() == pytest.approx(1.0)
    assert p.min() >= cfg.epsilon / 20 - 1e-12
    alive[[19, 18, 3]] = False
    p = position_probabilities(rank_logits(scores, cfg.temperature), alive, cfg.epsilon)
    assert p.sum() == pytest.approx(1.0)
    assert np.all(p[~alive] == 0)
    assert p[alive].min() >= cfg.epsilon / 17 - 1e-12


def test_logged_propensity_matches_the_empirical_frequency():
    cfg = ExploreConfig(temperature=1.5, epsilon=0.1)
    scores = np.array([3.0, 2.5, 2.0, 1.0, 0.5, 0.0])
    rng = np.random.default_rng(1)
    n = 20_000
    first = np.zeros(6)
    pair = 0
    logged_first = np.zeros(6)
    logged_pair = None
    for _ in range(n):
        s = sample_slate(scores, 2, cfg, rng)
        first[s.order[0]] += 1
        logged_first[s.order[0]] = s.propensity[0]
        if s.order[0] == 0 and s.order[1] == 1:
            pair += 1
            logged_pair = float(np.prod(s.propensity))
    assert np.allclose(first / n, logged_first, atol=0.012)
    assert logged_pair is not None
    assert pair / n == pytest.approx(
        logged_pair, abs=0.012
    )  # slate probability = product of the conditionals


def test_recomputed_log_probability_equals_the_logged_one():
    cfg = ExploreConfig()
    rng = np.random.default_rng(2)
    scores = rng.gamma(2.0, size=60)
    s = sample_slate(scores, 10, cfg, rng)
    assert slate_log_prob(scores, s.order, cfg) == pytest.approx(s.log_prob, rel=1e-12)


def test_same_seed_same_slate_and_constant_scores_mean_a_uniform_draw():
    cfg = ExploreConfig()
    scores = np.arange(30, dtype=float)
    a = sample_slate(scores, 8, cfg, np.random.default_rng(7))
    b = sample_slate(scores, 8, cfg, np.random.default_rng(7))
    assert a.order.tolist() == b.order.tolist()
    flat = sample_slate(np.ones(10), 3, cfg, np.random.default_rng(0))
    assert flat.propensity.tolist() == pytest.approx([1 / 10, 1 / 9, 1 / 8])


def test_better_scores_surface_more_often_and_k_is_capped_by_the_pool():
    cfg = ExploreConfig(temperature=1.2, epsilon=0.02)
    scores = np.linspace(1, 0, 60)
    rng = np.random.default_rng(3)
    top_hits = sum(int(0 in sample_slate(scores, 5, cfg, rng).order[:1]) for _ in range(400))
    assert 160 < top_hits < 300  # about 56% of 400: it leads often, but not always
    assert len(sample_slate(scores[:3], 10, cfg, rng).order) == 3
    assert len(sample_slate(np.empty(0), 10, cfg, rng).order) == 0


def test_exploration_does_not_depend_on_the_scale_or_shape_of_scores():
    cfg = ExploreConfig()
    base = np.array([9.0, 7.0, 4.0, 3.5, 1.0])
    a = rank_logits(base, cfg.temperature)
    assert np.array_equal(a, rank_logits(base * 1000 - 5, cfg.temperature))
    assert np.array_equal(a, rank_logits(np.exp(base), cfg.temperature))
    tied = rank_logits(np.array([2.0, 2.0, 1.0, 1.0, 0.0]), 1.0)
    assert tied.tolist() == [0.0, 0.0, -1.0, -1.0, -2.0]
