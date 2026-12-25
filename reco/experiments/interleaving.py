"""Team-draft interleaving (Radlinski, Kurup and Joachims, CIKM 2008, algorithm 2).

Two rankers are compared inside one list. Like two captains picking teams, the rankers take turns
adding their best item that is not in the list yet; a coin decides who picks first in each round.
Every item remembers the team that picked it, a click is credited to that team, and the ranker
whose team gets more clicks wins the impression.

Each visitor is their own control, so the comparison is free of the between-visitor variance that
an A/B test has to average away. That is where its sensitivity comes from. What it gives up: it
says which ranker is preferred, not by how much a business metric moves.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from reco.experiments.stats import sign_test_p

TEAM_A, TEAM_B, NO_TEAM = "a", "b", "-"


@dataclass
class Interleaved:
    items: list[int]
    teams: list[str]  # "a", "b", or "-" for an item appended after one ranking ran out (no credit)
    first: list[str]  # who won the coin in each round

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def team_draft(
    a: Sequence[int], b: Sequence[int], rng: np.random.Generator, k: int | None = None
) -> Interleaved:
    """Interleave rankings `a` and `b` (best first) into a list of at most `k` items.

    The loop is the paper's: it runs while both rankings still hold an item that is not in the list.
    A rail has a fixed length, so two things are added here and are not in the paper: the list stops
    at `k`, and if one ranking runs out before that, the other's remaining items fill the list
    without credit to either team.
    """
    a, b = [int(i) for i in a], [int(i) for i in b]
    limit = len(set(a) | set(b)) if k is None else int(k)
    items: list[int] = []
    teams: list[str] = []
    first: list[str] = []
    used: set[int] = set()
    n_a = n_b = 0
    ia = ib = 0  # pointers to each ranking's best item not yet in the list

    def advance(rank: list[int], i: int) -> int:
        while i < len(rank) and rank[i] in used:
            i += 1
        return i

    while len(items) < limit:
        ia, ib = advance(a, ia), advance(b, ib)
        if ia >= len(a) or ib >= len(b):
            break
        if n_a == n_b:
            first.append(TEAM_A if rng.integers(2) == 1 else TEAM_B)
        pick_a = n_a < n_b or (n_a == n_b and first[-1] == TEAM_A)
        item = a[ia] if pick_a else b[ib]
        items.append(item)
        teams.append(TEAM_A if pick_a else TEAM_B)
        used.add(item)
        n_a, n_b = n_a + pick_a, n_b + (not pick_a)
    for item in a[ia:] if ia < len(a) else b[ib:]:
        if len(items) >= limit:
            break
        if item not in used:
            items.append(item)
            teams.append(NO_TEAM)
            used.add(item)
    return Interleaved(items, teams, first)


def team_draft_batch(
    rank_a: np.ndarray, rank_b: np.ndarray, k: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Team-draft for many lists at once (for simulation). `rank_a` and `rank_b` are [n, m] item ids
    in 0..m-1, each row a full ranking of the same m items, and k <= m, so neither ranking can run
    out. Returns (items [n, k], team [n, k] with 0 for A and 1 for B).

    A coin is drawn at every step and used only when the teams are level, which has the same
    distribution as the one-list version."""
    rank_a, rank_b = np.asarray(rank_a), np.asarray(rank_b)
    n, m = rank_a.shape
    if rank_b.shape != (n, m) or k > m:
        raise ValueError("both rankings must order the same m items, and k must not exceed m")
    rows = np.arange(n)
    used = np.zeros((n, m), dtype=bool)
    items = np.empty((n, k), dtype=np.int64)
    team = np.empty((n, k), dtype=np.int8)
    n_a = np.zeros(n, dtype=np.int64)
    n_b = np.zeros(n, dtype=np.int64)
    ptr_a = np.zeros(n, dtype=np.int64)  # each ranking's best item not yet in the list
    ptr_b = np.zeros(n, dtype=np.int64)

    def advance(rank: np.ndarray, ptr: np.ndarray) -> np.ndarray:
        while True:
            stale = used[rows, rank[rows, ptr]]
            if not stale.any():
                return rank[rows, ptr]
            ptr[stale] += 1

    for j in range(k):
        coin = rng.random(n) < 0.5
        pick_a = (n_a < n_b) | ((n_a == n_b) & coin)
        item = np.where(pick_a, advance(rank_a, ptr_a), advance(rank_b, ptr_b))
        items[:, j] = item
        team[:, j] = np.where(pick_a, 0, 1)
        used[rows, item] = True
        n_a += pick_a
        n_b += ~pick_a
    return items, team


def credit(teams: Sequence[str], clicked_positions: Sequence[int]) -> tuple[int, int]:
    """(h_a, h_b): clicks on team A's items and on team B's (the paper's equations 4 and 5). Several
    clicks on one position count once."""
    h_a = h_b = 0
    for pos in set(int(p) for p in clicked_positions):
        if 0 <= pos < len(teams):
            h_a += teams[pos] == TEAM_A
            h_b += teams[pos] == TEAM_B
    return h_a, h_b


@dataclass
class InterleavingResult:
    units: int  # visitors with at least one interleaved impression
    wins_a: int  # visitors who preferred A
    wins_b: int
    ties: int  # visitors who clicked but preferred neither
    no_click: int
    delta: float  # (wins_b + ties / 2) / (wins_a + wins_b + ties) - 1/2; positive favours B
    ci_low: float
    ci_high: float
    p_value: float  # exact sign test on the untied visitors
    winner: str | None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def delta_ab(wins_a: Any, wins_b: Any, ties: Any) -> np.ndarray:
    """Chapelle, Joachims, Radlinski and Yue (TOIS 2012), equation 4, written for B against A (the
    challenger against the control). Zero means no preference."""
    wins_a, wins_b, ties = (np.asarray(v, dtype=np.float64) for v in (wins_a, wins_b, ties))
    total = wins_a + wins_b + ties
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total > 0, (wins_b + 0.5 * ties) / np.maximum(total, 1.0) - 0.5, 0.0)


def user_preference(
    h_a: np.ndarray, h_b: np.ndarray, unit: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse impressions to visitors. An impression is won by the team with more clicks; a visitor
    prefers the ranker that won more of their impressions. Returns (preference in {-1, 0, +1} with +1
    for B, clicked?) per visitor. Impressions of one visitor are not independent, so the visitor is
    the unit the test counts."""
    h_a, h_b = np.asarray(h_a, dtype=np.int64), np.asarray(h_b, dtype=np.int64)
    won = np.sign(h_b - h_a)
    clicked = (h_a + h_b) > 0
    if unit is None:
        return won, clicked
    _, idx = np.unique(np.asarray(unit), return_inverse=True)
    n = int(idx.max()) + 1 if len(idx) else 0
    score = np.bincount(idx, weights=won, minlength=n)
    any_click = np.bincount(idx, weights=clicked, minlength=n) > 0
    return np.sign(score).astype(np.int64), any_click


def interleaving_test(
    h_a: np.ndarray,
    h_b: np.ndarray,
    unit: np.ndarray | None = None,
    alpha: float = 0.05,
    n_boot: int = 1000,
    seed: int = 0,
) -> InterleavingResult:
    """Per-visitor sign test (ties dropped, the usual convention) and a percentile bootstrap over
    visitors for the preference statistic."""
    pref, clicked = user_preference(h_a, h_b, unit)
    wins_a, wins_b = int((pref < 0).sum()), int((pref > 0).sum())
    ties = int(((pref == 0) & clicked).sum())
    delta = float(delta_ab(wins_a, wins_b, ties))
    p = float(sign_test_p(wins_a, wins_b))
    lo = hi = delta
    judged = pref[clicked]
    if len(judged) > 1 and n_boot > 0:
        rng = np.random.default_rng(seed)
        # resampling visitors is a multinomial draw of the three outcome counts
        draws = rng.multinomial(
            len(judged), [wins_a / len(judged), wins_b / len(judged), ties / len(judged)], n_boot
        )
        boot = delta_ab(draws[:, 0], draws[:, 1], draws[:, 2])
        lo, hi = (float(q) for q in np.quantile(boot, [alpha / 2, 1 - alpha / 2]))
    winner = None
    if p < alpha and wins_a != wins_b:
        winner = TEAM_B if wins_b > wins_a else TEAM_A
    return InterleavingResult(
        units=len(pref), wins_a=wins_a, wins_b=wins_b, ties=ties, no_click=int((~clicked).sum()),
        delta=delta, ci_low=lo, ci_high=hi, p_value=p, winner=winner,
    )  # fmt: skip
