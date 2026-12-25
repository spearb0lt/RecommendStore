"""The adjacent-swap intervention and the examination curve it identifies, against a simulated
position-based click model whose curve is known."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pytest

from reco.experiments import position_bias as pb
from reco.experiments import simulate as sim
from reco.explore.sampler import ExploreConfig, sample_slate, slate_log_prob

CFG = pb.SwapConfig(enabled=True, rate=0.2, top_k=5, swap_prob=0.5, surfaces=("home_for_you",))


def test_the_swap_is_off_unless_asked_for_and_deterministic_in_the_seed():
    assert pb.draw_swap(None, 8, 1) is None
    assert pb.draw_swap(pb.SwapConfig(enabled=False), 8, 1) is None
    assert pb.draw_swap(CFG, 1, 1) is None and pb.draw_swap(CFG, 0, 1) is None  # nothing to swap
    assert [pb.draw_swap(CFG, 8, s) for s in range(50)] == [pb.draw_swap(CFG, 8, s) for s in range(50)]
    with pytest.raises(ValueError):
        pb.SwapConfig(enabled=True, swap_prob=0.0)
    with pytest.raises(ValueError):
        pb.SwapConfig(enabled=True, top_k=1)


def test_swap_decisions_have_the_logged_probabilities():
    n = 40_000
    records = [pb.draw_swap(CFG, 8, seed) for seed in range(n)]
    designated = [r for r in records if r.designated]
    assert len(designated) / n == pytest.approx(CFG.rate, abs=0.008)
    assert sum(r.swapped for r in designated) / len(designated) == pytest.approx(0.5, abs=0.02)
    pairs = Counter(r.pair for r in designated)
    assert set(pairs) == {(0, 1), (1, 2), (2, 3), (3, 4)}  # adjacent, inside the first top_k positions
    assert all(c / len(designated) == pytest.approx(0.25, abs=0.02) for c in pairs.values())
    # a short slate only offers the pairs it has
    assert {pb.draw_swap(CFG, 3, s).pair for s in range(4000)} == {None, (0, 1), (1, 2)}
    # the logged probabilities of all possible decisions add up to one, and match the frequencies
    not_designated = math.exp(pb.SwapRecord(False, CFG.rate).log_prob)
    each = math.exp(designated[0].log_prob)
    assert not_designated + 4 * 2 * each == pytest.approx(1.0)
    outcomes = Counter((r.pair, r.swapped) for r in designated)
    assert all(c / n == pytest.approx(each, abs=0.004) for c in outcomes.values())
    uneven = pb.SwapConfig(enabled=True, rate=0.5, top_k=3, swap_prob=0.2)
    recs = [pb.draw_swap(uneven, 6, s) for s in range(20_000)]
    total = sum(math.exp(r.log_prob) for r in {(r.designated, r.pair, r.swapped): r for r in recs}.values())
    assert total == pytest.approx(1.0)
    js = designated[0].to_json()
    assert js["designated"] and js["pair"] == list(designated[0].pair) and js["n_pairs"] == 4
    off = pb.SwapRecord(False, 0.2).to_json()
    assert set(off) == {"designated", "rate", "log_prob"} and off["log_prob"] == pytest.approx(math.log(0.8))


def test_a_swapped_slate_keeps_exact_propensities():
    """The swap happens after the draw. Each item keeps the propensity it was drawn with, so undoing
    the logged swap gives back a slate whose probability the sampler reproduces exactly."""
    explore = ExploreConfig()
    scores = np.linspace(1.0, 0.0, 30)
    swapped_seen = 0
    for seed in range(400):
        sampled = sample_slate(scores, 8, explore, np.random.default_rng(seed))
        record = pb.draw_swap(CFG, 8, seed)
        shown = pb.swap_sampled(sampled, record)
        if not (record.designated and record.swapped):
            assert shown is sampled
            continue
        swapped_seen += 1
        i, j = record.pair
        assert j == i + 1 and shown.order[i] == sampled.order[j] and shown.order[j] == sampled.order[i]
        assert shown.propensity[i] == sampled.propensity[j] and shown.greedy_rank[j] == sampled.greedy_rank[i]
        others = [p for p in range(8) if p not in (i, j)]
        assert (shown.order[others] == sampled.order[others]).all()
        assert shown.log_prob == pytest.approx(sampled.log_prob)  # the product does not care about order
        drawn = shown.order[pb.swap_positions(record, 8)]  # undo: the permutation is its own inverse
        assert (drawn == sampled.order).all()
        assert slate_log_prob(scores, drawn, explore) == pytest.approx(shown.log_prob)
        # and the displayed order is NOT what the sampler would be credited with
        assert slate_log_prob(scores, shown.order, explore) != pytest.approx(shown.log_prob)
    assert swapped_seen > 20


def test_the_estimator_recovers_a_known_examination_curve():
    rng = np.random.default_rng(0)
    log = sim.simulate_swap_log(rng, 800_000, k=8, eta=1.0, rate=0.5, top_k=8)  # 57,000 impressions per pair
    d = log.designated
    counts = pb.SwapCounts.from_arrays(log.pair[d], log.swapped[d], log.clicks[d], 7)
    curve = pb.examination_curve(counts)
    truth = 1.0 / np.arange(1, 9)
    est = np.asarray(curve.relative)
    assert est[0] == 1.0 and np.abs(est - truth).max() < 0.03
    assert np.abs(est[:5] / truth[:5] - 1).max() < 0.12
    assert curve.eta == pytest.approx(1.0, abs=0.08) and sum(curve.n_designated) == d.sum()
    lo, hi = np.asarray(curve.ci_low), np.asarray(curve.ci_high)
    assert (lo <= est).all() and (est <= hi).all() and ((lo <= truth) & (truth <= hi)).sum() >= 7
    assert np.all(np.diff(hi - lo) > -1e-9)  # uncertainty accumulates down the chain
    # click rates by position are confounded with relevance: the ranker put the better items first
    plain = log.clicks[~log.swapped].mean(axis=0)
    naive = plain / plain[0]
    assert np.all(np.diff(log.relevance) < 0)
    assert np.abs(naive - truth).max() > 0.1 and np.all(naive[1:] < truth[1:])
    # inverse-examination weights undo the bias: weighted click rates recover relative attractiveness
    weighted = plain * curve.weights(np.arange(8))
    assert weighted / weighted[0] == pytest.approx(log.relevance / log.relevance[0], rel=0.2)
    assert (
        np.abs(plain / plain[0] / (log.relevance / log.relevance[0]) - 1).max() > 0.5
    )  # unweighted: far off


def test_the_estimator_does_not_need_a_fair_coin_or_a_power_law():
    rng = np.random.default_rng(1)
    truth = np.array([1.0, 0.8, 0.75, 0.4, 0.38, 0.2])
    log = sim.simulate_swap_log(rng, 600_000, k=6, rate=0.5, top_k=6, swap_prob=0.25, examination=truth)
    d = log.designated
    counts = pb.SwapCounts.from_arrays(log.pair[d], log.swapped[d], log.clicks[d], 5)
    assert counts.n[:, 1].sum() / counts.n.sum() == pytest.approx(0.25, abs=0.01)
    est = np.asarray(pb.examination_curve(counts).relative)
    assert np.abs(est / truth - 1).max() < 0.08
    # the plain ratio of click counts (right only for a fair coin) is biased here
    clicks = counts.clicks_lower.sum(axis=1) / counts.clicks_upper.sum(axis=1)
    count_ratio = np.concatenate([[1.0], np.cumprod(clicks)])
    assert np.abs(count_ratio / truth - 1).max() > 0.15


def test_the_interval_covers_the_truth_about_as_often_as_it_says():
    rng = np.random.default_rng(2)
    truth = np.array([1.0, 0.6, 0.45, 0.3])
    reps, covered = 300, np.zeros(4)
    for _ in range(reps):
        log = sim.simulate_swap_log(rng, 30_000, k=4, rate=1.0, top_k=4, examination=truth)
        counts = pb.SwapCounts.from_arrays(log.pair, log.swapped, log.clicks, 3)
        c = pb.examination_curve(counts)
        covered += (np.asarray(c.ci_low) <= truth) & (truth <= np.asarray(c.ci_high))
    assert covered[0] == reps
    assert all(0.90 <= x / reps <= 0.995 for x in covered[1:])  # nominal 0.95


def test_counts_from_the_event_log_match_counts_from_arrays():
    rng = np.random.default_rng(3)
    log = sim.simulate_swap_log(rng, 5000, k=6, rate=1.0, top_k=5)
    a = pb.SwapCounts.from_arrays(log.pair, log.swapped, log.clicks, 4)
    b = pb.SwapCounts.empty(4)
    for pair, swapped, clicks in zip(log.pair, log.swapped, log.clicks, strict=True):
        b.add(int(pair), bool(swapped), set(np.flatnonzero(clicks).tolist()))
    b.add(17, True, {0})  # a pair outside the table is ignored
    for field in ("n", "clicks_upper", "clicks_lower"):
        assert (getattr(a, field) == getattr(b, field)).all()
    assert a.n.sum() == 5000


def test_weights_with_missing_data_clipping_and_a_round_trip(tmp_path):
    counts = pb.SwapCounts.empty(4)
    counts.n[:] = [[1000, 1000], [1000, 1000], [0, 0], [1000, 1000]]
    counts.clicks_upper[:] = [[200, 200], [100, 100], [0, 0], [40, 40]]
    counts.clicks_lower[:] = [[100, 100], [50, 50], [0, 0], [20, 20]]
    curve = pb.examination_curve(counts, surface="home_for_you")
    assert curve.relative[:3] == pytest.approx([1.0, 0.5, 0.25]) and curve.ratios[:2] == pytest.approx(
        [0.5, 0.5]
    )
    # the third pair has no data, so the chain stops there: later positions are unknown, not guessed
    assert all(math.isnan(x) for x in curve.relative[3:]) and len(curve.notes) == 1
    assert curve.eta == pytest.approx(1.0, abs=0.3)
    w = curve.weights(np.arange(8))
    assert w[:3] == pytest.approx([1.0, 2.0, 4.0])
    assert w[3] == pytest.approx(4**curve.eta) and np.all(np.diff(w) >= 0)  # the fitted power law fills in
    assert curve.weights([2], clip=3.0)[0] == 3.0 and pb.inverse_examination_weights(curve, [0])[0] == 1.0
    path = curve.save(tmp_path / "curves" / "examination.json")
    back = pb.ExaminationCurve.load(path)
    assert back.surface == "home_for_you" and back.weights(np.arange(8)) == pytest.approx(w)
    assert "NaN" not in path.read_text(encoding="utf-8")
    # no interventions at all: no correction rather than a made-up one
    nothing = pb.examination_curve(pb.SwapCounts.empty(3))
    assert nothing.eta is None and (nothing.weights(np.arange(4)) == 1.0).all() and len(nothing.notes) == 3


# ------------------------------------------------------------------ in the serving engine


def test_engine_swaps_after_the_draw_and_the_logged_slate_stays_auditable(tiny_engine, tiny_ds):
    from reco.data.store import VAL
    from reco.serving.engine import RecContext

    history = tiny_ds.histories(VAL).of(4).tolist()
    always = pb.SwapConfig(enabled=True, rate=1.0, top_k=6, swap_prob=0.5, surfaces=("home_for_you",))
    swapped_seen = unswapped_seen = 0
    for seed in range(60):
        plain = tiny_engine.recommend(RecContext(surface="home_for_you", history=history, seed=seed))
        assert plain.swap is None  # off unless the request asks for it
        slate = tiny_engine.recommend(
            RecContext(surface="home_for_you", history=history, seed=seed, position_swap=always)
        )
        rec = slate.swap
        assert rec["designated"] and rec["n_pairs"] == 5 and rec["pair"][1] == rec["pair"][0] + 1
        assert slate.pool_ids == plain.pool_ids and sorted(slate.items) == sorted(plain.items)
        if not rec["swapped"]:
            unswapped_seen += 1
            assert slate.items == plain.items and slate.propensities == plain.propensities
            continue
        swapped_seen += 1
        i, j = rec["pair"]
        # the slate drawn for this seed is unchanged; two neighbours traded places, with their numbers
        assert (slate.items[i], slate.items[j]) == (plain.items[j], plain.items[i])
        assert (slate.propensities[i], slate.propensities[j]) == (
            plain.propensities[j],
            plain.propensities[i],
        )
        assert (slate.scores[i], slate.greedy_ranks[j]) == (plain.scores[j], plain.greedy_ranks[i])
        rest = [p for p in range(len(plain.items)) if p not in (i, j)]
        assert [slate.items[p] for p in rest] == [plain.items[p] for p in rest]
        # audit from what is logged: undo the swap, then the sampler reproduces the propensities
        drawn = list(slate.items)
        drawn[i], drawn[j] = drawn[j], drawn[i]
        pos = {item: n for n, item in enumerate(slate.pool_ids)}
        logp = slate_log_prob(np.asarray(slate.pool_scores), [pos[x] for x in drawn], slate.explore)
        assert logp == pytest.approx(sum(math.log(p) for p in slate.propensities), rel=1e-6)
    assert swapped_seen > 10 and unswapped_seen > 10
    # a short slate offers fewer pairs, and a one-item slate none
    two = tiny_engine.recommend(
        RecContext(surface="home_for_you", history=history, seed=1, k=2, position_swap=always)
    )
    assert two.swap["n_pairs"] == 1 and two.swap["pair"] == [0, 1]
    one = tiny_engine.recommend(
        RecContext(surface="home_for_you", history=history, seed=1, k=1, position_swap=always)
    )
    assert one.swap is None


def test_engine_never_swaps_a_listing(tiny_engine, tiny_ds):
    from reco.data.store import VAL
    from reco.serving.engine import RecContext

    history = tiny_ds.histories(VAL).of(4).tolist()
    always = pb.SwapConfig(enabled=True, rate=1.0, top_k=6, surfaces=("listing_recommended",))
    ctx = dict(surface="listing_recommended", history=history, candidates=np.arange(0, 120), seed=5)
    plain, order_plain, _ = tiny_engine.order_listing(RecContext(**ctx))
    slate, order, _ = tiny_engine.order_listing(RecContext(**ctx, position_swap=always))
    assert slate.swap is None and slate.items == plain.items and (order == order_plain).all()
