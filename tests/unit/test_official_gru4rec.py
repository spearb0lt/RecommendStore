"""The harness that compares this project's GRU4Rec with the official implementation.

The official code is not part of the repository. The first tests use a stand-in network with the
same interface, so they run anywhere. The last one runs against a real clone when there is one in
`artifacts/external/` and is skipped otherwise (as in CI).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pd = pytest.importorskip("pandas")
pytestmark = pytest.mark.train

from reco import config  # noqa: E402
from reco.data.store import TRAIN  # noqa: E402
from reco.models.base import HistoryBatch  # noqa: E402
from reco.train import official_gru4rec as check  # noqa: E402

CLONE = config.ARTIFACTS / "external" / "GRU4Rec_PyTorch_Official"


class _StandIn(torch.nn.Module):
    """The parts of the official GRU4RecModel the adapter calls, with a tied input embedding."""

    def __init__(self, n_items: int, d: int) -> None:
        super().__init__()
        self.layers = [d]
        self.constrained_embedding = True
        self.embedding = 0
        self.Wy = torch.nn.Embedding(n_items, d)
        self.By = torch.nn.Embedding(n_items, 1)
        self.G = torch.nn.ModuleList([torch.nn.GRUCell(d, d)])

    def embed(self, X, H, Y=None):
        return self.Wy(X), self.Wy.weight, self.By.weight

    def hidden_step(self, X, H, training=False):
        X = self.G[0](X, H[0])
        H[0] = X
        return X

    def score_items(self, X, out, B):
        return torch.mm(X, out.T) + B.T


def _stand_in(n_known: int, item_ids: np.ndarray, d: int = 8):
    torch.manual_seed(0)
    model = _StandIn(n_known, d).eval()
    itemidmap = pd.Series(data=np.arange(n_known, dtype="int32"), index=item_ids, name="ItemIdx")
    return SimpleNamespace(
        model=model, device=torch.device("cpu"), data_iterator=SimpleNamespace(itemidmap=itemidmap)
    )


def _alone(gru, mapped: list[int]) -> np.ndarray:
    """Scores after feeding one mapped history step by step, with no batching at all."""
    model = gru.model
    with torch.no_grad():
        h = [torch.zeros((1, model.layers[0]))]
        for item in mapped:
            e, _, _ = model.embed(torch.tensor([item]), h, None)
            model.hidden_step(e, h, training=False)
        return model.score_items(h[-1], model.Wy.weight, model.By.weight).numpy()[0]


def test_sessions_frame_is_one_session_per_user_in_time_order(tiny_ds):
    frame = check.sessions_frame(tiny_ds, TRAIN)
    hist = tiny_ds.histories(TRAIN)
    lengths = hist.lengths()
    assert len(frame) == int(lengths[lengths >= 2].sum())
    assert frame.groupby("SessionId").size().min() >= 2  # a one-item history has no transition
    user = int(frame["SessionId"].iloc[0])
    np.testing.assert_array_equal(frame.loc[frame["SessionId"] == user, "ItemId"].to_numpy(), hist.of(user))
    ordered = frame.sort_values(["SessionId", "Time"], kind="stable")
    assert ordered.index.equals(frame.index)  # already in the order the official iterator wants


def test_adapter_maps_item_ids_and_matches_unbatched_scoring():
    n_items = 12
    # the official model numbers items in order of first appearance: here a shuffled subset
    known = np.array([7, 2, 9, 0, 5, 11, 3], dtype=np.int64)
    gru = _stand_in(len(known), known)
    adapter = check.OfficialAdapter(gru, n_items)

    histories = [
        np.array([7, 2, 9], dtype=np.int32),
        np.array([5], dtype=np.int32),
        np.array([0, 4, 11, 8, 3, 2], dtype=np.int32),  # 4 and 8 are unknown to the model
        np.array([], dtype=np.int32),
    ]
    scores = adapter.score(HistoryBatch(items=histories))
    assert scores.shape == (4, n_items) and scores.dtype == np.float32

    unknown = np.setdiff1d(np.arange(n_items), known)
    assert np.isneginf(scores[:, unknown]).all()  # an item without parameters cannot be recommended
    assert np.isfinite(scores[:, known]).all()

    position = {int(item): row for row, item in enumerate(known)}
    for row, history in enumerate(histories):
        mapped = [position[int(i)] for i in history if int(i) in position]
        np.testing.assert_allclose(scores[row, known], _alone(gru, mapped), rtol=1e-5, atol=1e-6)


def test_adapter_batch_order_does_not_change_a_users_scores():
    known = np.arange(10, dtype=np.int64)
    adapter = check.OfficialAdapter(_stand_in(10, known), 10)
    a = np.array([1, 2, 3, 4, 5], dtype=np.int32)
    b = np.array([9, 8], dtype=np.int32)
    together = adapter.score(HistoryBatch(items=[a, b]))
    swapped = adapter.score(HistoryBatch(items=[b, a]))
    np.testing.assert_allclose(together[0], swapped[1], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(together[1], swapped[0], rtol=1e-5, atol=1e-6)


def test_verdict_reads_the_intervals():
    hi = {"value": 0.012, "ci_low": 0.011, "ci_high": 0.013}
    lo = {"value": 0.008, "ci_low": 0.007, "ci_high": 0.009}
    near = {"value": 0.0115, "ci_low": 0.0105, "ci_high": 0.0125}
    assert "this project's GRU4Rec is ahead" in check.verdict(hi, lo)
    assert "the official GRU4Rec is ahead" in check.verdict(lo, hi)
    assert "not separated" in check.verdict(hi, near)


def test_missing_clone_is_reported_with_the_address(tmp_path):
    with pytest.raises(FileNotFoundError, match="GRU4Rec_PyTorch_Official"):
        check.load_official(tmp_path)


@pytest.mark.slow
@pytest.mark.skipif(not (CLONE / "gru4rec_pytorch.py").is_file(), reason="no clone of the official code")
def test_adapter_reproduces_the_official_evaluation(tiny_ds):
    """Recall and MRR computed from the adapter's scores equal the official `batch_eval`."""
    official = check.load_official(CLONE)
    spec = __import__("importlib.util").util.spec_from_file_location(
        "official_evaluation", CLONE / "evaluation.py"
    )
    import sys

    sys.modules.setdefault("gru4rec_pytorch", official)  # evaluation.py imports it by this name
    evaluation = __import__("importlib.util").util.module_from_spec(spec)
    spec.loader.exec_module(evaluation)

    params = {
        "loss": "cross-entropy", "constrained_embedding": True, "embedding": 0, "layers": [16],
        "n_epochs": 2, "batch_size": 32, "dropout_p_embed": 0.0, "dropout_p_hidden": 0.0,
        "learning_rate": 0.1, "momentum": 0.0, "n_sample": 64, "sample_alpha": 0.5, "logq": 1.0,
    }  # fmt: skip
    adapter, _ = check.train_official(official, tiny_ds, TRAIN, params, "cpu", "official_tiny")

    frame = check.sessions_frame(tiny_ds, TRAIN)
    sessions = frame["SessionId"].unique()[:80]
    test = frame[frame["SessionId"].isin(sessions)].copy()
    cutoff = 5
    recall, mrr = evaluation.batch_eval(
        adapter.gru, test, cutoff=[cutoff], batch_size=32, mode="conservative"
    )

    hits, reciprocal, n = 0.0, 0.0, 0
    for _, group in test.groupby("SessionId", sort=True):
        items = group["ItemId"].to_numpy()
        prefixes = [items[: i + 1].astype(np.int32) for i in range(len(items) - 1)]
        scores = adapter.score(HistoryBatch(items=prefixes))
        for row, target in enumerate(items[1:]):
            rank = int((scores[row] >= scores[row, target]).sum())  # the official "conservative" rank
            if rank <= cutoff:
                hits += 1
                reciprocal += 1.0 / rank
            n += 1
    assert n > 100
    assert recall[cutoff] == pytest.approx(hits / n, abs=1e-9)
    assert mrr[cutoff] == pytest.approx(reciprocal / n, abs=1e-6)
    assert Path(check.OUT_PATH).name == "gru4rec_official.json"


def test_a_stopped_run_keeps_its_validation_results(tmp_path):
    """One parameter file trains for hours: its result is reused only for the same data and settings."""
    out = tmp_path / "checks" / "gru4rec_official.json"
    partial = check.partial_path(out)
    assert partial.parent == out.parent and partial != out
    params = {"loss": "bpr-max", "layers": [224], "n_epochs": 10}
    entry = {"paramfile": "a", "params": params, "train_seconds": 1.0, "val": {"n_users": 5, "metrics": {}}}

    assert check.read_partial(partial, "v1", 100, "a", params) is None  # nothing saved yet
    check.write_partial(partial, "v1", 100, [entry])
    assert check.read_partial(partial, "v1", 100, "a", params) == entry
    assert check.read_partial(partial, "v1", 100, "a", {**params, "layers": (224,)}) == entry

    assert check.read_partial(partial, "v2", 100, "a", params) is None  # another dataset
    assert check.read_partial(partial, "v1", None, "a", params) is None  # other users
    assert check.read_partial(partial, "v1", 100, "b", params) is None  # another parameter file
    assert check.read_partial(partial, "v1", 100, "a", {**params, "n_epochs": 5}) is None  # edited file

    partial.write_text("{not json", encoding="utf-8")
    assert check.read_partial(partial, "v1", 100, "a", params) is None
