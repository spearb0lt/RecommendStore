"""ALS: the closed-form fold-in must be the same computation the library uses in training."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("implicit")
pytestmark = pytest.mark.train


@pytest.fixture(scope="module")
def als(tiny_ds):
    from reco.models.latent import ALS

    return ALS(factors=16, regularization=0.05, alpha=10.0, iterations=8, seed=0).fit(tiny_ds, upto=0)


def test_fold_in_matches_the_library_solver(als, tiny_ds):
    import scipy.sparse as sp
    from implicit.als import AlternatingLeastSquares

    from reco.models.base import HistoryBatch

    lib = AlternatingLeastSquares(
        factors=16, regularization=0.05, alpha=10.0, iterations=1, random_state=0, use_gpu=False
    )
    lib.item_factors = als.item_emb.copy()
    lib.user_factors = np.zeros((1, 16), dtype=np.float32)
    hist = tiny_ds.histories(0)
    for user in (0, 7, 123):
        items = hist.of(user)
        row = sp.csr_matrix(
            (np.ones(len(items), dtype=np.float32), (np.zeros(len(items), dtype=np.int32), items)),
            shape=(1, tiny_ds.n_items),
        )
        expected = lib.recalculate_user(0, row)
        got = als.user_vectors(HistoryBatch(items=[items]))[0]
        np.testing.assert_allclose(got, np.asarray(expected).ravel(), rtol=2e-3, atol=2e-4)


def test_als_is_personalised_and_round_trips(als, tiny_ds, tmp_path):
    from reco.data.store import VAL
    from reco.eval.evaluator import EvalConfig, evaluate
    from reco.models import load_model
    from reco.models.base import HistoryBatch
    from reco.models.popularity import MostPopular

    cfg = EvalConfig(split=VAL, ks=(10,), n_boot=0)
    ours = evaluate(als, tiny_ds, cfg).metrics["recall@10"]["value"]
    pop = evaluate(MostPopular().fit(tiny_ds, upto=0), tiny_ds, cfg).metrics["recall@10"]["value"]
    assert ours > 1.5 * pop
    als.save(tmp_path / "als")
    again = load_model(tmp_path / "als")
    batch = HistoryBatch(items=[np.array([3, 4, 80], dtype=np.int32), np.array([], dtype=np.int32)])
    np.testing.assert_allclose(again.score(batch), als.score(batch), rtol=1e-5, atol=1e-6)
    assert np.all(als.score(batch)[1] == 0)  # no history, no opinion
