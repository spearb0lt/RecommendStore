"""Semantic IDs and the beam search over them (NumPy only; the trained model is in test_train_models)."""

from __future__ import annotations

import numpy as np

from reco.models import semantic as S
from reco.models.base import HistoryBatch


def test_kmeans_finds_planted_clusters_and_leaves_no_cluster_empty():
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(5, 8)) * 10
    x = np.concatenate([c + rng.normal(size=(40, 8)) * 0.1 for c in centres]).astype(np.float32)
    centroids, assign = S.kmeans(x, 5, iters=20, seed=1)
    assert sorted(np.bincount(assign, minlength=5).tolist()) == [40] * 5
    for block in range(5):
        assert len(set(assign[block * 40 : (block + 1) * 40].tolist())) == 1
    assert np.abs(centroids[assign] - x).max() < 1.0
    # more clusters than points: every point is its own cluster
    few, labels = S.kmeans(x[:3], 10, seed=0)
    assert len(few) == 3 and sorted(labels.tolist()) == [0, 1, 2]
    # identical points cannot fill two clusters, and that is not an error
    _, same = S.kmeans(np.ones((6, 4), dtype=np.float32), 2, seed=0)
    assert len(set(same.tolist())) == 1


def test_each_residual_level_explains_more_and_codes_stay_inside_the_codebook():
    x = np.random.default_rng(3).normal(size=(600, 16)).astype(np.float32)
    books, codes, left = S.residual_kmeans(x, levels=3, k=8, seed=0)
    assert codes.shape == (600, 3) and codes.min() >= 0 and codes.max() < 8
    assert [b.shape for b in books] == [(8, 16)] * 3
    assert 1.0 > left[0] > left[1] > left[2] > 0.0
    # the reconstruction from the codes is what the last "left" measures
    rebuilt = x.mean(axis=0) + sum(books[level][codes[:, level]] for level in range(3))
    centred = x - x.mean(axis=0)
    assert np.isclose(((x - rebuilt) ** 2).sum() / (centred**2).sum(), left[2], rtol=1e-3)
    again = S.residual_kmeans(x, levels=3, k=8, seed=0)[1]
    assert np.array_equal(codes, again), "the same seed gives the same IDs"


def test_the_collision_code_makes_every_tuple_unique_and_counts_in_item_order():
    codes = np.array([[1, 2], [0, 0], [1, 2], [1, 2], [0, 0], [3, 1]])
    full = S.with_collision_code(codes)
    assert full[:, :2].tolist() == codes.tolist()
    assert full[:, 2].tolist() == [0, 0, 1, 2, 1, 0]
    assert len(np.unique(full, axis=0)) == len(full)


def _index(n: int = 60, seed: int = 0) -> S.CodeIndex:
    rng = np.random.default_rng(seed)
    return S.CodeIndex.build(S.with_collision_code(rng.integers(0, 4, size=(n, 2))))


def test_the_index_walks_every_item_to_itself_and_refuses_duplicates():
    index = _index()
    assert index.length == 3 and index.vocab == S.FIRST + int(index.sizes.sum())
    assert index.tokens.min() >= S.FIRST and index.tokens.max() < index.vocab
    # tokens of different positions never overlap
    spans = [set(np.unique(index.tokens[:, level]).tolist()) for level in range(3)]
    assert not (spans[0] & spans[1]) and not (spans[1] & spans[2])
    for item, row in enumerate(index.codes):
        prefix = 0
        for level, code in enumerate(row):
            key = prefix * int(index.sizes[level]) + int(code)
            prefix = int(np.searchsorted(index.keys[level], key))
            assert index.keys[level][prefix] == key
        assert index.item_of_leaf[prefix] == item
    try:
        S.CodeIndex.build(np.array([[0, 1], [0, 1]]))
    except AssertionError as exc:
        assert "collision code" in str(exc)
    else:
        raise AssertionError("two items with one ID were accepted")


def _fake_model(index: S.CodeIndex, seed: int = 0):
    """A stand-in for the network: the logits of a position depend on the token before it and on
    the history, which is enough to make the best item depend on the whole prefix."""
    rng = np.random.default_rng(seed)
    by_previous = rng.normal(size=(index.vocab, index.vocab)) * 2.0
    by_history = rng.normal(size=(7, index.vocab))

    def encode(src: np.ndarray) -> np.ndarray:
        return (src.sum(axis=1) % 7).astype(np.float32)[:, None, None]

    def decode(memory: np.ndarray, src: np.ndarray, prefix: np.ndarray) -> np.ndarray:
        """prefix [B, A, P]: the A prefixes of a history, the positions written so far."""
        assert prefix.ndim == 3 and len(memory) == len(src) == len(prefix), "one memory per history"
        return by_previous[prefix] + by_history[memory[:, 0, 0].astype(int)][:, None, None, :]

    return encode, decode


def _exhaustive(encode, decode, index: S.CodeIndex, src: np.ndarray) -> np.ndarray:
    """Log-probability of every item for every row, one item at a time."""
    memory = encode(src)
    out = np.zeros((len(src), len(index.codes)))
    for item in range(len(index.codes)):
        prefix = np.concatenate([[S.BOS], index.tokens[item][:-1]])[None, :].repeat(len(src), axis=0)
        logits = decode(memory, src, prefix[:, None, :])[:, 0]
        for level in range(index.length):
            lo = S.FIRST + int(index.offsets[level])
            block = logits[:, level, lo : lo + int(index.sizes[level])]
            logp = block - block.max(axis=1, keepdims=True)
            logp = logp - np.log(np.exp(logp).sum(axis=1, keepdims=True))
            out[:, item] += logp[:, index.codes[item, level]]
    return out


def test_a_wide_beam_is_the_exhaustive_ranking_and_a_narrow_one_returns_real_items():
    index = _index()
    encode, decode = _fake_model(index)
    batch = HistoryBatch(items=[np.array([3, 7]), np.array([11]), np.array([5, 5, 9, 2])])
    src = index.history_tokens(batch, max_len=3)
    assert src.shape == (3, 9) and (src[1, :6] == 0).all() and (src[1, 6:] == index.tokens[11]).all()
    truth = _exhaustive(encode, decode, index, src)

    n = len(index.codes)
    items, scores = S.beam_search(encode, decode, index, src, beam=n)
    assert items.shape == (3, n) and (np.sort(items, axis=1) == np.arange(n)).all()
    assert np.allclose(scores, np.take_along_axis(truth, items, axis=1), atol=1e-4)
    assert (np.diff(scores, axis=1) <= 1e-6).all(), "best first"
    assert (items[:, 0] == truth.argmax(axis=1)).all()

    narrow, narrow_scores = S.beam_search(encode, decode, index, src, beam=5)
    assert narrow.shape == (3, 5) and narrow.min() >= 0
    assert all(len(set(row.tolist())) == 5 for row in narrow)
    assert np.allclose(narrow_scores, np.take_along_axis(truth, narrow, axis=1), atol=1e-4)

    # a beam wider than the catalog is padded, not invented
    wide, wide_scores = S.beam_search(encode, decode, index, src, beam=n + 10)
    assert (wide[:, n:] == -1).all() and np.isneginf(wide_scores[:, n:]).all()
    assert (wide[:, :n] == items).all()


def test_a_search_among_some_items_is_the_exhaustive_ranking_of_those_items():
    index = _index()
    encode, decode = _fake_model(index)
    batch = HistoryBatch(items=[np.array([3, 7]), np.array([11]), np.array([5, 5, 9, 2])])
    src = index.history_tokens(batch, max_len=3)
    truth = _exhaustive(encode, decode, index, src)
    n = len(index.codes)
    among = np.random.default_rng(3).permutation(n)[: n // 3]  # not sorted, on purpose

    part = index.restricted_to(among)
    assert (part.history_tokens(batch, max_len=3) == src).all(), "histories still use every item"
    items, scores = S.beam_search(encode, decode, part, src, beam=len(among))
    assert (np.sort(items, axis=1) == np.sort(among)).all(), "these items and nothing else"
    # the probabilities are the model's own, not rescaled to the part
    assert np.allclose(scores, np.take_along_axis(truth, items, axis=1), atol=1e-4)
    assert (items[:, 0] == among[truth[:, among].argmax(axis=1)]).all()
    # the best of the part is found even where the unrestricted beam would not hold it
    narrow, _ = S.beam_search(encode, decode, index, src, beam=3)
    top3, _ = S.beam_search(encode, decode, part, src, beam=3)
    assert np.isin(top3, among).all() and not np.isin(narrow, among).all()


def test_the_model_scores_a_part_of_the_catalog_by_searching_it():
    index = _index()
    encode, decode = _fake_model(index)
    n = len(index.codes)
    model = S.SemanticIDModel(max_len=3, beam=4)
    model.index, model.n_items = index, n
    model.encode, model.decode = encode, decode  # in place of the two ONNX sessions
    batch = HistoryBatch(items=[np.array([3, 7]), np.array([], dtype=np.int32), np.array([5, 9, 2])])
    truth = _exhaustive(encode, decode, index, index.history_tokens(batch, max_len=3))
    among = np.random.default_rng(4).permutation(n)[: n // 2]

    part = model.score_among(batch, among)
    assert part.shape == (3, len(among)) and part.dtype == np.float32
    assert (part[1] == 0.0).all(), "no history, no signal"
    for row in (0, 2):
        reached = np.flatnonzero(np.isfinite(part[row]))
        assert len(reached) == 4, "the beam width, all of it spent on the part"
        assert np.allclose(part[row, reached], truth[row, among[reached]], atol=1e-4)
    # a beam as wide as the part is its exact order
    items, _ = model.generate(batch, beam=len(among), among=among)
    for row in (0, 2):
        assert items[row].tolist() == among[np.argsort(-truth[row, among], kind="stable")].tolist()
    assert (items[1] == -1).all()
    # the plain score is the same search over everything, cut to the same columns
    whole = model.score(batch)[:, among]
    assert np.isfinite(whole[[0, 2]]).sum() < np.isfinite(part[[0, 2]]).sum()


def test_generate_skips_empty_histories_and_scores_only_what_the_beam_reached():
    index = _index()
    encode, decode = _fake_model(index)
    batch = HistoryBatch(items=[np.array([], dtype=np.int32), np.array([4, 8])])
    params = {"max_len": 3, "beam": 6}
    # one row per call: the batch is cut into pieces and put together again
    items, scores = S.generate(encode, decode, index, batch, params, rows_per_call=6)
    assert (items[0] == -1).all() and np.isneginf(scores[0]).all()
    assert items[1].min() >= 0 and np.isfinite(scores[1]).all()
    dense = S.scores_from_beams(items, scores, len(index.codes))
    assert np.isfinite(dense[1]).sum() == 6 and not np.isfinite(dense[0]).any()
    assert set(np.flatnonzero(np.isfinite(dense[1])).tolist()) == set(items[1].tolist())
    assert dense[1, items[1, 0]] == scores[1, 0]
