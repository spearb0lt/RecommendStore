"""Team-draft interleaving: the drafting procedure, the click credit and the per-visitor test."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from reco.experiments import interleaving as il
from reco.experiments import simulate as sim
from reco.experiments import stats as st


def test_team_draft_follows_the_papers_procedure():
    rng = np.random.default_rng(0)
    for _ in range(300):
        m = int(rng.integers(2, 12))
        a = rng.permutation(20)[:m].tolist()
        b = rng.permutation(20)[:m].tolist()
        k = int(rng.integers(1, m + 1))
        out = il.team_draft(a, b, rng, k=k)
        assert len(out.items) == len(set(out.items)) == len(out.teams) <= k
        team_a = [i for i, t in zip(out.items, out.teams, strict=True) if t == il.TEAM_A]
        team_b = [i for i, t in zip(out.items, out.teams, strict=True) if t == il.TEAM_B]
        # each captain picked from their own ranking, best first
        assert team_a == [i for i in a if i in team_a] and team_b == [i for i in b if i in team_b]
        assert abs(len(team_a) - len(team_b)) <= 1  # they take turns
        # every pick was the picker's best item not yet in the list
        seen: set[int] = set()
        for item, team in zip(out.items, out.teams, strict=True):
            if team != il.NO_TEAM:
                rank = a if team == il.TEAM_A else b
                assert item == next(i for i in rank if i not in seen)
            seen.add(item)
        # one coin per round, and it decides who picks first in that round
        drafted = [t for t in out.teams if t != il.NO_TEAM]
        assert drafted[0::2] == out.first


def test_team_draft_edge_cases():
    rng = np.random.default_rng(1)
    same = il.team_draft([5, 6, 7, 8], [5, 6, 7, 8], rng)
    assert same.items == [5, 6, 7, 8] and set(same.teams) == {il.TEAM_A, il.TEAM_B}
    # the paper's loop stops when one ranking runs out; a rail of fixed length is then filled from the
    # other ranking, and those items earn no credit
    short = il.team_draft([1], [2, 3, 4, 5], rng, k=4)
    assert set(short.items[:2]) == {1, 2} and short.items[2:] == [3, 4]
    assert short.teams[short.items.index(1)] == il.TEAM_A and short.teams[2:] == [il.NO_TEAM, il.NO_TEAM]
    # item 2 is drafted by B only if B won the coin; if A picked first, A is exhausted and 2 is filler
    assert short.teams[short.items.index(2)] == (il.TEAM_B if short.first == [il.TEAM_B] else il.NO_TEAM)
    none = il.team_draft([], [2, 3], rng, k=2)
    assert none.items == [2, 3] and none.teams == [il.NO_TEAM, il.NO_TEAM] and none.first == []
    assert il.team_draft([], [], rng, k=3).items == []
    # deterministic given the generator's seed
    x = il.team_draft([1, 2, 3, 4], [4, 3, 2, 1], np.random.default_rng(9), k=4)
    y = il.team_draft([1, 2, 3, 4], [4, 3, 2, 1], np.random.default_rng(9), k=4)
    assert x == y


def test_the_draft_is_fair_a_random_clicker_prefers_nobody():
    """The property team-draft was designed for: when clicks ignore relevance, neither ranker wins."""
    rng = np.random.default_rng(2)
    a, b = [0, 1, 2, 3, 4, 5], [3, 0, 5, 1, 4, 2]
    wins = Counter()
    first = Counter()
    for _ in range(20_000):
        out = il.team_draft(a, b, rng, k=5)
        first[out.teams[0]] += 1
        h_a, h_b = il.credit(out.teams, [int(rng.integers(5))])
        wins["a" if h_a > h_b else "b"] += 1
    assert abs(first["a"] / 20_000 - 0.5) < 0.012
    assert float(st.sign_test_p(wins["a"], wins["b"])) > 0.01


def test_batch_draft_has_the_same_distribution_as_the_reference():
    a, b = np.array([0, 1, 2, 3]), np.array([3, 1, 0, 2])
    n = 40_000
    rng = np.random.default_rng(3)
    items, team = il.team_draft_batch(np.tile(a, (n, 1)), np.tile(b, (n, 1)), 3, rng)
    batch = Counter((tuple(i), tuple(t)) for i, t in zip(items.tolist(), team.tolist(), strict=True))
    ref = Counter()
    for _ in range(n):
        out = il.team_draft(a.tolist(), b.tolist(), rng, k=3)
        ref[(tuple(out.items), tuple(0 if t == il.TEAM_A else 1 for t in out.teams))] += 1
    assert set(batch) == set(ref) and len(ref) == 4  # two coins decide everything in three picks
    for key in ref:
        assert batch[key] / n == pytest.approx(ref[key] / n, abs=0.012)
    # invariants on random rankings
    ra = np.argsort(rng.random((500, 9)), axis=1)
    rb = np.argsort(rng.random((500, 9)), axis=1)
    items, team = il.team_draft_batch(ra, rb, 6, rng)
    assert all(len(set(row)) == 6 for row in items.tolist())
    assert (np.abs((team == 0).sum(axis=1) - (team == 1).sum(axis=1)) <= 1).all()
    for row in range(50):
        mine = [i for i, t in zip(items[row], team[row], strict=True) if t == 0]
        assert mine == [i for i in ra[row] if i in mine]
    with pytest.raises(ValueError):
        il.team_draft_batch(ra, rb, 10, rng)


def test_click_credit():
    teams = ["a", "b", "b", "a", "-"]
    assert il.credit(teams, []) == (0, 0)
    assert il.credit(teams, [0, 1, 2]) == (1, 2)
    assert il.credit(teams, [1, 1, 1, 0]) == (1, 1)  # a tile clicked three times is one click
    assert il.credit(teams, [4, 9, -1]) == (0, 0)  # a filler item and positions outside the list
    # Chapelle et al., equation 4, for B against A
    assert float(il.delta_ab(40, 60, 0)) == pytest.approx(0.1)
    assert float(il.delta_ab(30, 30, 40)) == 0.0 and float(il.delta_ab(0, 0, 0)) == 0.0
    assert float(il.delta_ab(10, 20, 10)) == pytest.approx((20 + 5) / 40 - 0.5)


def test_the_visitor_is_the_unit_not_the_impression():
    # one visitor with 200 impressions that favour A must not outvote 30 visitors who each favour B
    h_a = np.array([1] * 200 + [0] * 30)
    h_b = np.array([0] * 200 + [1] * 30)
    unit = np.array(["heavy"] * 200 + [f"v{i}" for i in range(30)])
    per_visitor = il.interleaving_test(h_a, h_b, unit)
    assert (per_visitor.wins_a, per_visitor.wins_b, per_visitor.units) == (1, 30, 31)
    assert per_visitor.winner == "b" and per_visitor.p_value < 1e-6 and per_visitor.delta > 0.4
    assert per_visitor.ci_low > 0 and per_visitor.ci_low <= per_visitor.delta <= per_visitor.ci_high
    per_impression = il.interleaving_test(h_a, h_b)
    assert per_impression.winner == "a"  # the wrong answer, for comparison
    # ties and visitors who never clicked are counted but do not vote
    mixed = il.interleaving_test(
        np.array([1, 0, 1, 0, 2]), np.array([1, 0, 0, 0, 2]), np.array([1, 2, 3, 4, 5])
    )
    assert (mixed.wins_a, mixed.wins_b, mixed.ties, mixed.no_click) == (1, 0, 2, 2)
    assert mixed.winner is None and mixed.p_value == 1.0
    empty = il.interleaving_test(np.array([], dtype=int), np.array([], dtype=int))
    assert empty.units == 0 and empty.p_value == 1.0 and empty.delta == 0.0


def test_interleaving_finds_the_better_ranker_and_holds_its_level_when_there_is_none():
    rng = np.random.default_rng(4)
    better = sim.simulate_rankers(rng, 3000, sim.RankerWorld(noise_a=0.30, noise_b=0.15))
    assert better.expected_b > better.expected_a  # B really is better in this world
    res = il.interleaving_test(better.h_a, better.h_b)
    assert res.winner == "b" and res.p_value < 0.01 and res.ci_low > 0
    # equal rankers: 600 experiments of 500 visitors; the exact sign test rejects at most alpha
    same = sim.simulate_rankers(rng, 600 * 500, sim.RankerWorld(noise_a=0.30, noise_b=0.30))
    pref = np.sign(same.h_b - same.h_a).reshape(600, 500)
    p = st.sign_test_p((pref < 0).sum(axis=1), (pref > 0).sum(axis=1))
    assert (p < 0.05).mean() <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 600)


def test_interleaving_needs_less_traffic_than_an_ab_test_on_the_same_visitors():
    rng = np.random.default_rng(5)
    reps, n = 200, 1000
    t = sim.simulate_rankers(rng, reps * n, sim.RankerWorld(noise_a=0.30, noise_b=0.15))
    shape = (reps, n)
    half = n // 2  # A/B: the first half of each experiment sees A, the second half B
    a, b = t.clicks_a.reshape(shape)[:, :half], t.clicks_b.reshape(shape)[:, half:]
    p_ab = st.z_from_moments(*st.moments(a), *st.moments(b))[2]
    pref = np.sign(t.h_b - t.h_a).reshape(shape)
    p_il = st.sign_test_p((pref < 0).sum(axis=1), (pref > 0).sum(axis=1))
    power_ab, power_il = (p_ab < 0.05).mean(), (p_il < 0.05).mean()
    assert power_il > 0.8 and power_ab < 0.5 and power_il > power_ab + 0.3
