"""The multi-task ranker as a pipeline stage: `MultiTaskScorer` behind the engine's ranker interface.

The engine asks a learned ranker for three things: `bind` (where its retrievers live), `rank` (one
score per merged candidate) and `explain` (what moved each score). This class answers them with the
exported multi-task network, so a policy can name it under `ranker:` exactly like the LightGBM
ranker. No PyTorch here: scoring is ONNX Runtime and NumPy.

What it ranks by. The network gives one probability per funnel stage for every candidate. `objective`
picks the stage whose probability orders the list (`purchase` by default: the probability that an
impression ends in a purchase). All candidates are scored at the same slot, so the position feature
cancels out of the order.

The store model is trained on SIMULATED logs. `simulated` says so, the published model.json carries
it in `meta`, and every policy that uses it must set `trained_on: simulated`.

The probabilities are for ordering, not for reading as rates: on the simulator's own test split the
served model under-predicts cart and purchase (see docs/multitask-ranker.md).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from reco.data.store import Dataset
from reco.models.base import HistoryBatch, Recommender
from reco.rank.multitask import STORE_CATEGORICAL, STORE_DENSE, MultiTaskScorer, store_features

Lookup = Callable[[str], Recommender | None]

# The history width of the simulated world the store model is trained in (`WorldConfig.history_len`).
# The `history_len` feature is the filled share of that width, so serving pads to the same width.
SIM_HISTORY_LEN = 20
# Rows per ONNX call when every item of the catalog is scored (offline evaluation only).
_CHUNK = 16_384

LABELS = {
    "log_popularity": "Popularity (standardised)",
    "rating": "Mean rating (standardised)",
    "log_price": "Log price",
    "category_share": "Share of the history in this department",
    "shelf_share": "Share of the history in this category",
    "last_same_category": "Same department as the last item",
    "last_same_shelf": "Same category as the last item",
    "price_gap": "Log price minus the history's average",
    "abs_price_gap": "Distance from the history's average log price",
    "price_gap_last": "Log price minus the last item's",
}


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1.0 - 1e-9)
    return np.log(p) - np.log1p(-p)


class MultiTaskRanker(Recommender):
    name = "multitask"
    family = "ranker"

    def __init__(
        self,
        objective: str = "purchase",
        position: int = 0,
        history_len: int = SIM_HISTORY_LEN,
        **params: Any,
    ) -> None:
        super().__init__(objective=objective, position=int(position), history_len=int(history_len), **params)
        self.scorer: MultiTaskScorer | None = None
        self._lookup: Lookup | None = None

    # ------------------------------------------------------------------ wiring

    @classmethod
    def from_scorer(cls, scorer: MultiTaskScorer, **params: Any) -> MultiTaskRanker:
        if scorer.items is None:
            raise ValueError("only a model with a store item table can rank store candidates")
        obj = cls(**params)
        if obj.params["objective"] not in scorer.tasks:
            raise ValueError(f"objective {obj.params['objective']!r} is not one of {scorer.tasks}")
        obj.scorer = scorer
        obj.n_items = scorer.items.n_items
        obj.meta = {
            "simulated": scorer.simulated,
            "trained_on": "simulated" if scorer.simulated else scorer.spec.source,
            "tasks": list(scorer.tasks),
            "source": scorer.spec.source,
        }
        return obj

    @property
    def simulated(self) -> bool:
        """True when the network was trained on simulated logs. Show it wherever its order is shown."""
        return bool(self.scorer is not None and self.scorer.simulated)

    def bind(self, lookup: Lookup | Mapping[str, Recommender]) -> MultiTaskRanker:
        """Part of the ranker interface. This ranker reads no retriever, so there is nothing to look up."""
        self._lookup = lookup.get if isinstance(lookup, Mapping) else lookup
        return self

    # ------------------------------------------------------------------ scoring

    def _history(self, history: np.ndarray) -> np.ndarray:
        """The latest `history_len` items, oldest first, padded on the left with -1."""
        width = self.params["history_len"]
        tail = np.asarray(history, dtype=np.int64).ravel()[-width:]
        out = np.full(width, -1, dtype=np.int64)
        if len(tail):
            out[width - len(tail) :] = tail
        return out

    def _features(self, history: np.ndarray, cands: np.ndarray) -> np.ndarray:
        assert self.scorer is not None and self.scorer.items is not None, "ranker is not loaded"
        return store_features(self.scorer.items, self._history(history), cands, self.params["position"])

    def _column(self) -> int:
        assert self.scorer is not None
        return self.scorer.tasks.index(self.params["objective"])

    def stages(self, history: np.ndarray, cands: np.ndarray) -> dict[str, np.ndarray]:
        """Probability of every funnel stage for the candidates of one history, each [M]."""
        assert self.scorer is not None, "ranker is not loaded"
        cands = np.asarray(cands, dtype=np.int64).ravel()
        if len(cands) == 0:
            return {task: np.empty(0, dtype=np.float64) for task in self.scorer.tasks}
        probs = self.scorer.predict(self._features(history, cands))
        return {task: probs[:, k].astype(np.float64) for k, task in enumerate(self.scorer.tasks)}

    def rank(self, history: np.ndarray, cands: np.ndarray, lists: Any = None) -> np.ndarray:
        """Ranker scores for the given candidates of one history (higher is better): the probability
        of the objective stage. `lists` (the retrievers' lists) is accepted and not used."""
        return self.stages(history, cands)[self.params["objective"]]

    def explain(
        self, history: np.ndarray, cands: np.ndarray, lists: Any = None, top: int = 6
    ) -> list[list[dict[str, Any]]]:
        """Per candidate, the item features that move its score most against the other candidates.

        The network has no additive decomposition, so this is an occlusion measure: the change in the
        log-odds of the objective stage when one feature is replaced by its mean over the candidates
        given here. Positive means the item's own value ranks it higher than the list's average value
        would. The numbers do not sum to the score. Features that are equal for every candidate (slot,
        history length) cannot change the order and are left out.
        """
        assert self.scorer is not None, "ranker is not loaded"
        cands = np.asarray(cands, dtype=np.int64).ravel()
        m = len(cands)
        if m == 0:
            return []
        X = self._features(history, cands)
        c = len(STORE_CATEGORICAL)
        varying = [j for j, name in enumerate(STORE_DENSE) if name in LABELS and np.ptp(X[:, c + j]) > 0]
        if m < 2 or not varying:
            return [[] for _ in range(m)]
        occluded = np.repeat(X[None, :, :], len(varying), axis=0)  # [F, M, width]
        for row, j in enumerate(varying):
            occluded[row, :, c + j] = X[:, c + j].mean()
        col = self._column()
        base = _logit(self.scorer.predict(X)[:, col])
        without = _logit(self.scorer.predict(occluded.reshape(-1, X.shape[1]))[:, col]).reshape(
            len(varying), m
        )
        delta = base[None, :] - without
        out = []
        for i in range(m):
            order = np.argsort(-np.abs(delta[:, i]), kind="stable")[:top]
            out.append(
                [
                    {
                        "feature": LABELS[STORE_DENSE[varying[r]]],
                        "value": float(X[i, c + varying[r]]),
                        "contribution": float(delta[r, i]),
                    }
                    for r in order
                    if delta[r, i] != 0.0
                ]
            )
        return out

    # ------------------------------------------------------------------ Recommender interface

    def fit(self, ds: Dataset, upto: int = 0) -> MultiTaskRanker:
        raise NotImplementedError(
            "the multi-task ranker is trained by `reco rank multitask train` and published with "
            "`reco rank multitask publish`"
        )

    def score(self, batch: HistoryBatch) -> np.ndarray:
        """Objective-stage probability of every item for every history, float32 [B, n_items]."""
        assert self.scorer is not None, "ranker is not loaded"
        everything = np.arange(self.n_items, dtype=np.int64)
        out = np.empty((len(batch), self.n_items), dtype=np.float32)
        col = self._column()
        for row, history in enumerate(batch.items):
            for start in range(0, self.n_items, _CHUNK):
                part = everything[start : start + _CHUNK]
                out[row, part] = self.scorer.predict(self._features(history, part))[:, col]
        return out

    def _save(self, path: Path) -> None:
        assert self.scorer is not None and self.scorer.items is not None, "ranker is not loaded"
        (path / "model.onnx").write_bytes(self.scorer._bytes)
        self.scorer.spec.save(path / "spec.json")
        self.scorer.items.save(path / "items.npz")

    def _load(self, path: Path) -> None:
        self.scorer = MultiTaskScorer.load(path)
        if self.scorer.items is None:
            raise ValueError(f"{path} has no items.npz: not a store model")
