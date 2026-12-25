"""Metrics checked against values worked out by hand."""

from __future__ import annotations

import math

import numpy as np

from reco.eval import metrics as M

# two users, K = 5
#   user 0: relevant items appear at ranks 1 and 4; they have 3 relevant items in total
#   user 1: no hits; 2 relevant items
HITS = np.array([[True, False, False, True, False], [False, False, False, False, False]])
N_REL = np.array([3, 2])


def test_recall():
    np.testing.assert_allclose(M.recall_at_k(HITS, N_REL, 5), [2 / 3, 0.0])
    np.testing.assert_allclose(M.recall_at_k(HITS, N_REL, 3), [1 / 3, 0.0])


def test_precision_and_hitrate():
    np.testing.assert_allclose(M.precision_at_k(HITS, 5), [2 / 5, 0.0])
    np.testing.assert_allclose(M.hitrate_at_k(HITS, 5), [1.0, 0.0])


def test_mrr_uses_first_hit_only():
    np.testing.assert_allclose(M.mrr_at_k(HITS, 5), [1.0, 0.0])
    later = np.array([[False, False, True, True, False]])
    np.testing.assert_allclose(M.mrr_at_k(later, 5), [1 / 3])
    np.testing.assert_allclose(M.mrr_at_k(later, 2), [0.0])


def test_ndcg_by_hand():
    # DCG = 1/log2(2) + 1/log2(5); ideal for 3 relevant items in 5 slots = 1/log2(2)+1/log2(3)+1/log2(4)
    dcg = 1.0 + 1.0 / math.log2(5)
    idcg = 1.0 + 1.0 / math.log2(3) + 1.0 / math.log2(4)
    np.testing.assert_allclose(M.ndcg_at_k(HITS, N_REL, 5), [dcg / idcg, 0.0])


def test_ndcg_is_one_for_a_perfect_list_even_with_more_relevant_than_k():
    hits = np.ones((1, 3), dtype=bool)
    np.testing.assert_allclose(M.ndcg_at_k(hits, np.array([10]), 3), [1.0])


def test_diversity():
    same = np.array([[7, 7, 7, 7]])
    distinct = np.array([[1, 2, 3, 4]])
    half = np.array([[1, 1, 2, 2]])  # 6 pairs, 2 of them same-category
    np.testing.assert_allclose(M.intra_list_diversity(same), [0.0])
    np.testing.assert_allclose(M.intra_list_diversity(distinct), [1.0])
    np.testing.assert_allclose(M.intra_list_diversity(half), [1 - 2 / 6])


def test_novelty_is_higher_for_rare_items():
    pop = np.array([1000, 1])
    common = M.novelty(np.array([[0]]), pop, n_users=2000)
    rare = M.novelty(np.array([[1]]), pop, n_users=2000)
    assert rare[0] > common[0]


def test_bootstrap_interval_contains_mean_and_is_deterministic():
    values = np.random.default_rng(1).random(500)
    mean, lo, hi = M.bootstrap_ci(values, n_boot=200, seed=3)
    assert lo < mean < hi
    assert M.bootstrap_ci(values, n_boot=200, seed=3) == (mean, lo, hi)
    assert (
        M.bootstrap_ci(np.array([]), n_boot=10)[0] != M.bootstrap_ci(np.array([]), n_boot=10)[0]
    )  # nan != nan
