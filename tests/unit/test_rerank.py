"""Re-rankers: each one must be a permutation with sorted scores, and must do what its paper says."""

from __future__ import annotations

import numpy as np
import pytest

from reco.rerank import diversity
from reco.rerank.rules import RERANKERS

ALL = ("diversify", "mmr", "dpp", "calibrate", "exposure_cap")


def _pool(catalog, n=40, seed=0):
    rng = np.random.default_rng(seed)
    ids = rng.permutation(catalog.n_items)[:n].astype(np.int64)
    scores = np.sort(rng.random(n))[::-1].copy()
    return ids, scores


@pytest.mark.parametrize("name", ALL)
def test_every_reranker_returns_a_permutation_with_sorted_scores(tiny_catalog, name):
    ids, scores = _pool(tiny_catalog)
    ctx = {"k": 8, "history": [0, 1, 2, 41, 42]}
    out_ids, out_scores = RERANKERS[name](ids.copy(), scores.copy(), tiny_catalog, ctx)
    assert sorted(out_ids.tolist()) == sorted(ids.tolist())
    assert len(out_scores) == len(ids)
    assert np.all(np.diff(out_scores) <= 1e-12)
    assert np.isfinite(out_scores).all()


def _clustered_vectors(n_items, clusters, seed=0):
    """Unit vectors that are almost identical inside a cluster and nearly orthogonal across."""
    rng = np.random.default_rng(seed)
    centres = np.linalg.qr(rng.normal(size=(16, 16)))[0][: clusters.max() + 1]
    v = centres[clusters] + 0.01 * rng.normal(size=(n_items, 16))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_mmr_with_full_weight_on_relevance_changes_nothing(tiny_catalog):
    ids, scores = _pool(tiny_catalog)
    out_ids, _ = diversity.mmr(ids, scores, tiny_catalog, {"k": 8, "mmr_lambda": 1.0})
    assert out_ids.tolist() == ids.tolist()


def test_mmr_breaks_up_near_duplicates(tiny_catalog):
    n = tiny_catalog.n_items
    clusters = np.arange(n) % 4
    vectors = _clustered_vectors(n, clusters)
    ids = np.concatenate(
        [np.flatnonzero(clusters == c)[:6] for c in range(4)]
    )  # cluster 0 first, then 1, ...
    scores = np.linspace(1.0, 0.5, len(ids))
    out_ids, _ = diversity.mmr(ids, scores, tiny_catalog, {"k": 8, "mmr_lambda": 0.3, "vectors": vectors})
    assert clusters[ids[:4]].tolist() == [0, 0, 0, 0]  # relevance order is one cluster
    # with most of the weight on novelty, one item of each cluster comes before any repeat
    assert sorted(clusters[out_ids[:4]].tolist()) == [0, 1, 2, 3]
    # at 0.5 the relevance gap to the last cluster outweighs a repeat: the trade-off is graded
    half, _ = diversity.mmr(ids, scores, tiny_catalog, {"k": 8, "mmr_lambda": 0.5, "vectors": vectors})
    assert clusters[half[:4]].tolist() == [0, 1, 2, 0]
    assert out_ids[0] == ids[0]  # the most relevant item still leads


def test_dpp_greedy_matches_brute_force_determinants(tiny_catalog):
    n = tiny_catalog.n_items
    vectors = _clustered_vectors(n, np.arange(n) % 5, seed=1)
    ids, scores = _pool(tiny_catalog, n=12, seed=3)
    ctx = {"k": 4, "window": 12, "dpp_theta": 1.5, "vectors": vectors}
    out_ids, _ = diversity.dpp(ids, scores, tiny_catalog, ctx)

    from reco.explore.sampler import scale_scores

    q = np.exp(1.5 * scale_scores(scores))
    sim = np.clip((1 + vectors[ids] @ vectors[ids].T) / 2, 0, 1)
    kernel = q[:, None] * sim * q[None, :] + 1e-9 * np.eye(12)
    chosen: list[int] = []
    for _ in range(6):
        best = max(
            (i for i in range(12) if i not in chosen),
            key=lambda i: np.linalg.slogdet(kernel[np.ix_([*chosen, i], [*chosen, i])])[1],
        )
        chosen.append(best)
    assert out_ids[:6].tolist() == ids[chosen].tolist()


def test_dpp_prefers_a_spread_out_set(tiny_catalog):
    n = tiny_catalog.n_items
    clusters = np.arange(n) % 4
    vectors = _clustered_vectors(n, clusters)
    ids = np.concatenate([np.flatnonzero(clusters == c)[:6] for c in range(4)])
    scores = np.linspace(1.0, 0.8, len(ids))
    out_ids, _ = diversity.dpp(ids, scores, tiny_catalog, {"k": 8, "dpp_theta": 1.0, "vectors": vectors})
    assert len(set(clusters[out_ids[:4]].tolist())) == 4


def test_calibration_matches_the_history_mix(tiny_catalog):
    l1 = tiny_catalog.cat_l1
    groups = np.unique(l1)
    a, b = np.flatnonzero(l1 == groups[0]), np.flatnonzero(l1 == groups[1])
    history = [*a[:7].tolist(), *b[:3].tolist()]  # 70% group A, 30% group B
    ids = np.concatenate([a[10:30], b[10:30]])  # every A candidate outranks every B candidate
    scores = np.linspace(1.0, 0.5, len(ids))
    ctx = {"k": 10, "window": 40, "history": history, "calibration_lambda": 0.9}
    out_ids, _ = diversity.calibrate(ids, scores, tiny_catalog, ctx)
    top = l1[out_ids[:10]]
    assert (top == groups[0]).sum() == 7 and (top == groups[1]).sum() == 3
    assert (l1[ids[:10]] == groups[0]).all()  # relevance alone would have shown only group A

    same, _ = diversity.calibrate(ids, scores, tiny_catalog, {**ctx, "calibration_lambda": 0.0})
    assert same.tolist() == ids.tolist()
    untouched, _ = diversity.calibrate(ids, scores, tiny_catalog, {"k": 10, "history": []})
    assert untouched.tolist() == ids.tolist()


def test_exposure_cap_bounds_head_exposure(tiny_catalog):
    pop = tiny_catalog.popularity
    threshold = np.quantile(pop, 0.9)
    head, tail = np.flatnonzero(pop >= threshold), np.flatnonzero(pop < threshold)
    ids = np.concatenate([head[:12], tail[:20]])  # the head outranks the tail everywhere
    scores = np.linspace(1.0, 0.1, len(ids))
    k = 10
    out_ids, out_scores = diversity.exposure_cap(
        ids, scores, tiny_catalog, {"k": k, "head_exposure_cap": 0.5}
    )
    weight = 1.0 / np.log2(np.arange(k) + 2.0)
    share = weight[pop[out_ids[:k]] >= threshold].sum() / weight.sum()
    assert share <= 0.5 + 1e-9
    assert (pop[ids[:k]] >= threshold).all()  # before: all head
    assert out_scores.tolist() == scores.tolist()
    assert out_ids[0] == ids[0]  # the best head item keeps the first position
    # with no tail candidates the cap cannot be met and the list is still filled
    only_head, _ = diversity.exposure_cap(
        head[:12], scores[:12], tiny_catalog, {"k": k, "head_exposure_cap": 0.5}
    )
    assert sorted(only_head.tolist()) == sorted(head[:12].tolist())


def test_business_rules_filter_the_pool_so_sampling_cannot_undo_them(tiny_catalog):
    ids, scores = _pool(tiny_catalog, n=60, seed=5)
    brand = lambda i: tiny_catalog.brand[int(i)].lower()  # noqa: E731
    n_brands = len({b.lower() for b in tiny_catalog.brand if b})
    k = min(6, n_brands)  # the synthetic catalog has few brands; the rule can hold for that many slots
    before = [b for b in map(brand, ids[:k]) if b]
    assert len(before) > len(set(before))  # relevance order alone repeats a brand

    one, one_scores = diversity.business_rules(ids, scores, tiny_catalog, {"k": k, "max_per_brand": 1})
    named = [b for b in map(brand, one) if b]
    assert len(named) == len(set(named))  # holds for the whole pool, not only the first k
    assert len(one) >= k and len(one_scores) == len(one)
    assert set(one.tolist()) <= set(ids.tolist()) and len(set(one.tolist())) == len(one)
    position = {int(i): r for r, i in enumerate(ids)}
    assert [position[int(i)] for i in one] == sorted(position[int(i)] for i in one)  # input order kept
    assert (np.diff(one_scores) <= 1e-12).all()

    two, _ = diversity.business_rules(ids, scores, tiny_catalog, {"k": 8, "max_per_brand": 2})
    counts = np.unique([b for b in map(brand, two) if b], return_counts=True)[1]
    assert counts.max() <= 2

    ceiling = float(np.median(tiny_catalog.price[ids]))
    capped, _ = diversity.business_rules(ids, scores, tiny_catalog, {"k": 8, "price_ceiling": ceiling})
    assert (tiny_catalog.price[capped] <= ceiling).all() and len(capped) >= 8

    # a rule nothing can satisfy still fills the slate, with the best rule-breakers
    cheapest = float(tiny_catalog.price[ids].min())
    filled, _ = diversity.business_rules(ids, scores, tiny_catalog, {"k": 8, "price_ceiling": cheapest / 2})
    assert filled.tolist() == ids[:8].tolist()


def test_similarity_falls_back_to_the_catalog(tiny_catalog):
    ids = np.arange(12)
    sim = diversity.similarity(ids, tiny_catalog, {})
    assert sim.shape == (12, 12) and np.allclose(np.diag(sim), 1.0)
    assert np.allclose(sim, sim.T) and sim.min() >= 0 and sim.max() <= 1
    vectors = np.zeros((tiny_catalog.n_items, 4))  # an item without an embedding: no vector similarity
    assert np.allclose(diversity.similarity(ids, tiny_catalog, {"vectors": vectors}), sim)
