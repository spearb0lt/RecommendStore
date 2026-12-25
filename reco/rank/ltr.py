"""The learned ranker: LightGBM LambdaMART over the merged candidates (Burges, 2010).

The ranker is a `Recommender` like every other model, so the offline evaluator scores it through the
same `score()` the store calls:

    history -> each retriever's top n -> union of candidates -> feature rows -> booster -> scores

In the serving engine the retrieval step has already run (with the request's eligibility rules), so
the engine hands the lists over and calls `rank()`; `score()` runs the retrieval itself. Both paths
meet in `features.build` and one booster call, which is what keeps offline and online identical.

The ranker does not own its retrievers. `bind()` gives it a way to look them up, so the same saved
ranker works on top of whichever fitted retrievers the deployment has loaded.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from reco.data.store import VAL, Dataset
from reco.models.base import HistoryBatch, Recommender
from reco.rank import features as F
from reco.rank.candidates import NO_EVIDENCE_AT_ZERO, top_n_rows

Lists = dict[str, tuple[np.ndarray, np.ndarray]]
Lookup = Callable[[str], Recommender | None]

# Items outside the candidate set keep a defined order (by popularity) far below every candidate.
_OUTSIDE = -1.0e4


class LTRRanker(Recommender):
    name = "ltr"
    family = "ranker"

    def __init__(
        self, sources: list[dict[str, Any]] | None = None, text_model: str | None = "text_emb", **params: Any
    ) -> None:
        super().__init__(sources=[dict(s) for s in (sources or [])], text_model=text_model, **params)
        self.booster: Any = None
        self.table: F.ItemTable | None = None
        self._lookup: Lookup | None = None
        self._models: dict[str, Recommender | None] = {}

    # ------------------------------------------------------------------ wiring

    @property
    def source_names(self) -> list[str]:
        return [s["model"] for s in self.params["sources"]]

    @property
    def feature_names(self) -> list[str]:
        return F.feature_names(self.source_names)

    def bind(self, lookup: Lookup | Mapping[str, Recommender]) -> LTRRanker:
        """Tell the ranker where its retrievers (and the text vectors) come from."""
        self._lookup = lookup.get if isinstance(lookup, Mapping) else lookup
        self._models = {}
        return self

    def _model(self, name: str) -> Recommender | None:
        if name not in self._models:
            found = self._lookup(name) if self._lookup is not None else None
            if found is None:
                return None  # not cached: it may be published later
            self._models[name] = found
        return self._models[name]

    def vectors(self) -> np.ndarray | None:
        name = self.params.get("text_model")
        model = self._model(name) if name else None
        return getattr(model, "item_emb", None) if model is not None else None

    # ------------------------------------------------------------------ the two halves

    def candidates(self, batch: HistoryBatch) -> list[tuple[np.ndarray, Lists]]:
        """For each history: the candidate ids (sorted) and every retriever's ranked list."""
        lens = [len(h) for h in batch.items]
        per_user: list[Lists] = [{} for _ in lens]
        for src in self.params["sources"]:
            model = self._model(src["model"])
            if model is None:
                continue
            scores = np.array(model.score(batch), dtype=np.float32, copy=True)
            if model.family in NO_EVIDENCE_AT_ZERO:
                scores[scores <= 0] = -np.inf
            scores[~np.isfinite(scores)] = -np.inf
            for row, hist in enumerate(batch.items):
                if len(hist):
                    scores[row, hist] = -np.inf
            ids, vals = top_n_rows(scores, int(src.get("n", 200)))
            for row in range(len(lens)):
                if model.uses_history and lens[row] == 0:
                    continue
                keep = np.isfinite(vals[row])
                if keep.any():
                    per_user[row][src["model"]] = (
                        ids[row][keep].astype(np.int64),
                        vals[row][keep].astype(np.float64),
                    )
        out: list[tuple[np.ndarray, Lists]] = []
        for lists in per_user:
            cands = (
                np.unique(np.concatenate([ids for ids, _ in lists.values()]))
                if lists
                else np.empty(0, dtype=np.int64)
            )
            out.append((cands, lists))
        return out

    def features(self, history: np.ndarray, cands: np.ndarray, lists: Lists) -> np.ndarray:
        assert self.table is not None, "ranker has no item table"
        return F.build(self.table, self.source_names, history, cands, lists, self.vectors())

    def rank(self, history: np.ndarray, cands: np.ndarray, lists: Lists) -> np.ndarray:
        """Ranker scores for the given candidates of one history (higher is better)."""
        assert self.booster is not None, "ranker is not fitted"
        if len(cands) == 0:
            return np.empty(0, dtype=np.float64)
        return np.asarray(self.booster.predict(self.features(history, cands, lists)), dtype=np.float64)

    def explain(
        self, history: np.ndarray, cands: np.ndarray, lists: Lists, top: int = 6
    ) -> list[list[dict[str, Any]]]:
        """Per candidate, the features that moved its score most (LightGBM's built-in contributions,
        which sum with a constant to the score)."""
        assert self.booster is not None, "ranker is not fitted"
        if len(cands) == 0:
            return []
        X = self.features(history, cands, lists)
        contrib = np.asarray(self.booster.predict(X, pred_contrib=True))[:, :-1]
        names = self.feature_names
        out = []
        for row in range(len(cands)):
            order = np.argsort(-np.abs(contrib[row]), kind="stable")[:top]
            out.append(
                [
                    {
                        "feature": F.label(names[j]),
                        "value": float(X[row, j]) if np.isfinite(X[row, j]) else None,
                        "contribution": float(contrib[row, j]),
                    }
                    for j in order
                    if contrib[row, j] != 0.0
                ]
            )
        return out

    # ------------------------------------------------------------------ Recommender interface

    def fit(self, ds: Dataset, upto: int = VAL) -> LTRRanker:
        """Train on the labels of period `upto` with features from before it.

        The bound retrievers must have been fitted on the periods before `upto`.
        """
        from reco.rank.train import fit_ranker

        fit_ranker(self, ds, label_split=upto)
        return self

    def score(self, batch: HistoryBatch) -> np.ndarray:
        assert self.booster is not None and self.table is not None, "ranker is not fitted"
        per_user = self.candidates(batch)
        out = np.tile((_OUTSIDE + self.table.log_pop).astype(np.float32), (len(batch), 1))
        rows = [
            self.features(batch.items[row], cands, lists)
            for row, (cands, lists) in enumerate(per_user)
            if len(cands)
        ]
        if not rows:
            return out
        pred = np.asarray(self.booster.predict(np.concatenate(rows)), dtype=np.float32)
        start = 0
        for row, (cands, _) in enumerate(per_user):
            if len(cands):
                out[row, cands] = pred[start : start + len(cands)]
                start += len(cands)
        return out

    def _save(self, path: Path) -> None:
        assert self.booster is not None and self.table is not None
        (path / "booster.txt").write_text(self.booster.model_to_string(), encoding="utf-8")
        self.table.save(path / "items.npz")

    def _load(self, path: Path) -> None:
        import lightgbm as lgb

        self.booster = lgb.Booster(model_str=(path / "booster.txt").read_text(encoding="utf-8"))
        self.table = F.ItemTable.load(path / "items.npz")
