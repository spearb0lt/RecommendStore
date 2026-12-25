"""Models whose user side is a small neural encoder exported to ONNX.

Training happens in reco/train/ with PyTorch; what is saved is

    encoder.onnx   history -> user vector (or history -> scores, for the autoencoder)
    item_emb.npy   the item side

so serving needs only ONNX Runtime and NumPy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from reco.data.store import Dataset
from reco.models.base import EmbeddingModel, HistoryBatch, Recommender


def _session(model_bytes: bytes, threads: int = 2):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    return ort.InferenceSession(model_bytes, sess_options=opts, providers=["CPUExecutionProvider"])


class SequenceEncoderModel(EmbeddingModel):
    """SASRec, GRU4Rec and the two-tower user tower.

    encoder.onnx:  input  `seq`  int64 [B, max_len], right-aligned, 0 = padding, item i stored as i + 1
                   output `user` float32 [B, d]
    scores = user @ item_emb.T (+ item_bias)
    """

    name = "sequence"
    family = "sequential"
    needs_torch_to_fit = True

    def __init__(
        self, label: str = "sequence", max_len: int = 50, family: str = "sequential", **p: Any
    ) -> None:
        super().__init__(label=label, max_len=max_len, family=family, **p)
        self.name = label
        self.family = family
        self._sess = None
        self._onnx_bytes: bytes | None = None

    def fit(self, ds: Dataset, upto: int = 0) -> SequenceEncoderModel:
        raise RuntimeError(f"{self.name} is trained by reco.train; load an exported artifact instead")

    def attach(
        self, onnx_path: Path, item_emb: np.ndarray, item_bias: np.ndarray | None = None
    ) -> SequenceEncoderModel:
        self._onnx_bytes = Path(onnx_path).read_bytes()
        self.item_emb = np.asarray(item_emb, dtype=np.float32)
        self.item_bias = None if item_bias is None else np.asarray(item_bias, dtype=np.float32)
        self.n_items = self.item_emb.shape[0]
        self._sess = None
        return self

    def _ensure(self):
        if self._sess is None:
            assert self._onnx_bytes is not None, "no encoder attached"
            self._sess = _session(self._onnx_bytes)
        return self._sess

    def user_vectors(self, batch: HistoryBatch) -> np.ndarray:
        seq = batch.padded(int(self.params["max_len"]))
        out = self._ensure().run(["user"], {"seq": seq})[0].astype(np.float32)
        empty = np.fromiter((len(x) == 0 for x in batch.items), dtype=bool, count=len(batch))
        if empty.any():
            out[empty] = 0.0  # no history: no signal, the pipeline falls back to other retrievers
        return out

    def score(self, batch: HistoryBatch) -> np.ndarray:
        scores = super().score(batch)
        empty = np.fromiter((len(x) == 0 for x in batch.items), dtype=bool, count=len(batch))
        if empty.any():
            scores[empty] = 0.0
        return scores

    def _save(self, path: Path) -> None:
        super()._save(path)
        assert self._onnx_bytes is not None
        (path / "encoder.onnx").write_bytes(self._onnx_bytes)

    def _load(self, path: Path) -> None:
        super()._load(path)
        self._onnx_bytes = (path / "encoder.onnx").read_bytes()
        self._sess = None


class AutoencoderModel(Recommender):
    """Mult-VAE. model.onnx: input `x` float32 [B, n_items] (binary history) -> `scores` [B, n_items]."""

    name = "multvae"
    family = "latent"
    needs_torch_to_fit = True

    def __init__(self, label: str = "multvae", **p: Any) -> None:
        super().__init__(label=label, **p)
        self.name = label
        self._sess = None
        self._onnx_bytes: bytes | None = None

    def fit(self, ds: Dataset, upto: int = 0) -> AutoencoderModel:
        raise RuntimeError("Mult-VAE is trained by reco.train; load an exported artifact instead")

    def attach(self, onnx_path: Path, n_items: int) -> AutoencoderModel:
        self._onnx_bytes = Path(onnx_path).read_bytes()
        self.n_items = n_items
        self._sess = None
        return self

    def score(self, batch: HistoryBatch) -> np.ndarray:
        if self._sess is None:
            assert self._onnx_bytes is not None, "no model attached"
            self._sess = _session(self._onnx_bytes, threads=4)
        x = np.asarray(batch.csr(self.n_items).todense(), dtype=np.float32)
        x[x > 0] = 1.0
        return self._sess.run(["scores"], {"x": x})[0].astype(np.float32)

    def _save(self, path: Path) -> None:
        assert self._onnx_bytes is not None
        (path / "model.onnx").write_bytes(self._onnx_bytes)

    def _load(self, path: Path) -> None:
        self._onnx_bytes = (path / "model.onnx").read_bytes()
        self._sess = None
