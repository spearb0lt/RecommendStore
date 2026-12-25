"""The learned position-bias model (reco/experiments/position_model.py) and the simulated log it is
checked on. SIMULATED DATA throughout."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from reco.experiments import position_model as pm
from reco.experiments import simulate as sim
from reco.explore.sampler import ExploreConfig, slate_log_prob

K = 8


def test_posteriors_are_equation_one_of_the_paper():
    examined, relevant = pm._posteriors(np.array([False, True]), np.array([0.5, 0.5]), np.array([0.4, 0.4]))
    # no click: theta (1 - gamma) / (1 - theta gamma) = 0.3 / 0.8 and (1 - theta) gamma / (1 - theta gamma) = 0.2 / 0.8
    assert examined == pytest.approx([0.375, 1.0]) and relevant == pytest.approx([0.25, 1.0])
    # a non-click at a position that is always examined says the item is not relevant
    examined, relevant = pm._posteriors(np.array([False]), np.array([1.0]), np.array([0.7]))
    assert examined == pytest.approx([1.0]) and relevant == pytest.approx([0.0])


def test_draw_orders_follows_the_stores_exploration_rule():
    cfg = ExploreConfig(temperature=1.2, epsilon=0.1)
    scores = np.array([0.3, 2.0, -1.0, 0.9, 0.1])
    n = 200_000
    orders = sim.draw_orders(np.random.default_rng(3), np.tile(scores, (n, 1)), 3, cfg)
    assert orders.shape == (n, 3) and all(len(set(row)) == 3 for row in orders[:2000])
    seen = np.unique(orders, axis=0, return_counts=True)
    freq = {tuple(int(v) for v in o): c / n for o, c in zip(*seen, strict=True)}
    for order in itertools.permutations(range(5), 3):
        expected = float(np.exp(slate_log_prob(scores, np.array(order), cfg)))
        assert freq.get(order, 0.0) == pytest.approx(expected, abs=4 * np.sqrt(expected / n) + 1e-4)
    # without exploration it is the top of the ranking, which the store never serves
    greedy = sim.draw_orders(np.random.default_rng(0), np.tile(scores, (4, 1)), 3, None)
    assert (greedy == np.array([1, 3, 0])).all()


def test_the_personal_log_is_what_it_says():
    log = sim.simulate_personal_log(np.random.default_rng(5), 60_000, k=K, explore=ExploreConfig(), rate=0.1)
    assert log.item.shape == log.clicks.shape == log.relevance.shape == (60_000, K)
    assert log.features.shape == (60_000, K, 2)
    assert all(len(set(row)) == K for row in log.item[:3000].tolist())  # a slate never repeats an item
    assert log.designated.mean() == pytest.approx(0.1, abs=0.006)
    assert (
        log.swapped[log.designated].mean() == pytest.approx(0.5, abs=0.03)
        and not log.swapped[~log.designated].any()
    )
    assert log.examination == pytest.approx(1.0 / np.arange(1, K + 1))
    # clicks follow examination times relevance at every position
    expected = log.examination * log.relevance.mean(axis=0)
    assert log.clicks.mean(axis=0) == pytest.approx(expected, abs=0.008)
    # the ranker personalises: better items sit higher, and one item is more relevant where it sits higher
    plain = ~log.designated
    by_pos = log.relevance[plain].mean(axis=0)
    assert by_pos[0] > by_pos[3] > by_pos[7]
    top, low = log.relevance[plain][:, :2].ravel(), log.relevance[plain][:, 6:].ravel()
    items_top, items_low = log.item[plain][:, :2].ravel(), log.item[plain][:, 6:].ravel()
    mean_top = np.bincount(items_top, top, log.n_items) / np.maximum(
        np.bincount(items_top, minlength=log.n_items), 1
    )
    mean_low = np.bincount(items_low, low, log.n_items) / np.maximum(
        np.bincount(items_low, minlength=log.n_items), 1
    )
    both = (np.bincount(items_top, minlength=log.n_items) > 5) & (
        np.bincount(items_low, minlength=log.n_items) > 5
    )
    assert both.sum() > 200 and (mean_top[both] > mean_low[both]).mean() > 0.8
    with pytest.raises(ValueError, match="catalog"):
        sim.simulate_personal_log(np.random.default_rng(0), 10, candidates=24, n_items=40)


def test_a_swap_moves_the_item_with_everything_known_about_it():
    rng_a, rng_b = np.random.default_rng(11), np.random.default_rng(11)
    with_swaps = sim.simulate_personal_log(rng_a, 5000, k=K, explore=None, rate=1.0, swap_prob=0.5)
    without = sim.simulate_personal_log(rng_b, 5000, k=K, explore=None, rate=0.0)
    rows = np.flatnonzero(with_swaps.swapped)
    assert len(rows) > 2000
    up, low = with_swaps.pair[rows], with_swaps.pair[rows] + 1
    for name in ("item", "relevance", "features"):
        a, b = getattr(with_swaps, name), getattr(without, name)
        assert (a[rows, up] == b[rows, low]).all() and (a[rows, low] == b[rows, up]).all()
    untouched = np.flatnonzero(~with_swaps.swapped)
    assert (with_swaps.item[untouched] == without.item[untouched]).all()


def _planted_table(rng, theta, n_keys=400, per_cell=600):
    gamma = rng.uniform(0.05, 0.9, n_keys)
    shown = np.full((n_keys, len(theta)), per_cell, dtype=np.float64)
    clicked = rng.binomial(per_cell, theta[None, :] * gamma[:, None]).astype(np.float64)
    return shown, clicked


def test_standard_em_recovers_a_planted_curve_when_items_sit_everywhere():
    theta = 1.0 / np.arange(1, K + 1) ** 0.8
    shown, clicked = _planted_table(np.random.default_rng(2), theta)
    fit = pm.em_identifiers(shown, clicked)
    assert fit.converged and fit.theta[0] == 1.0 and (fit.relative == fit.theta).all()
    assert np.abs(fit.relative - theta).max() < 0.01
    assert -1.0 < fit.log_likelihood < 0.0 and fit.trace[-1] < fit.trace[0]
    doc = fit.to_json()
    assert doc["relative"][0] == 1.0 and doc["iterations"] == fit.iterations and doc["converged"]
    # the table is the sufficient statistic of the rows it was counted from
    rng = np.random.default_rng(4)
    keys, pos = rng.integers(0, 30, 5000), rng.integers(0, K, 5000)
    clicks = rng.random(5000) < 0.3
    shown, clicked = pm.count_table(keys, pos, clicks, 30, K)
    assert shown.sum() == 5000 and clicked.sum() == clicks.sum()
    assert (
        shown[3, 2] == ((keys == 3) & (pos == 2)).sum()
        and clicked[3, 2] == (clicks & (keys == 3) & (pos == 2)).sum()
    )
    empty = np.zeros((3, K))
    with pytest.raises(ValueError, match="every position"):
        pm.em_identifiers(empty, empty)


def _rows(log):
    plain = ~log.designated
    clicks = log.clicks[plain]
    pos = np.broadcast_to(np.arange(K), clicks.shape)
    return plain, clicks, pos, log.features[plain].reshape(-1, 2)


def test_regression_em_is_right_where_one_relevance_per_item_is_not():
    log = sim.simulate_personal_log(np.random.default_rng(8), 60_000, k=K, explore=ExploreConfig())
    truth = log.examination
    plain, clicks, pos, x = _rows(log)
    by_item = pm.em_identifiers(*pm.count_table(log.item[plain], pos, clicks, log.n_items, K))
    fit, model = pm.regression_em(x, pos.ravel(), clicks.ravel(), K, rounds=60, seed=1)
    err_item, err_features = np.abs(by_item.relative - truth).max(), np.abs(fit.relative - truth).max()
    naive = np.abs(pm.naive_curve(clicks) - truth).max()
    assert (
        err_features < 0.025 and err_item > 0.04 and naive > err_item
    )  # too steep by item, as by click rate
    assert (by_item.relative[1:] < truth[1:]).all()
    assert fit.theta[0] == 1.0 and fit.iterations <= 60 and len(model.boosters) == fit.iterations
    assert fit.log_likelihood > by_item.log_likelihood - 0.01
    gamma = model.predict(x[:2000])
    assert gamma.shape == (2000,) and (gamma > 0).all() and (gamma < 1).all()
    assert np.corrcoef(gamma, log.relevance[plain].ravel()[:2000])[0, 1] > 0.7
    # the same seed gives the same fit, another seed another draw of the labels
    small = (x[:40_000], pos.ravel()[:40_000], clicks.ravel()[:40_000], K)
    one, two = (pm.regression_em(*small, rounds=4, seed=1)[0] for _ in range(2))
    other = pm.regression_em(*small, rounds=4, seed=2)[0]
    assert (one.theta == two.theta).all() and one.trace == two.trace and (one.theta != other.theta).any()
    # features that leave out what the ranker ranked by fail like the identifier
    part, _ = pm.regression_em(x[:, :1], pos.ravel(), clicks.ravel(), K, rounds=60, seed=1)
    assert np.abs(part.relative - truth).max() > 2 * err_features


def test_regression_em_refuses_rows_that_do_not_line_up():
    x = np.zeros((10, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="one entry per impression row"):
        pm.regression_em(x, np.zeros(9, dtype=np.int64), np.zeros(10, dtype=bool), 2)
    with pytest.raises(ValueError, match="every position"):
        pm.regression_em(x, np.zeros(10, dtype=np.int64), np.zeros(10, dtype=bool), 2)
