"""Shared pieces for the trainers: device and seeding, training data views, the in-training
validation hook, and the bookkeeping for "best epoch so far"."""

from __future__ import annotations

import copy
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from typing import Any

import numpy as np
import torch

from reco.data.store import TRAIN, VAL, Dataset, Histories
from reco.eval.evaluator import EvalConfig, evaluate
from reco.models.base import HistoryBatch, Recommender


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def pick_device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002  (third-party code may still use the global generator)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------------------
# data views
# --------------------------------------------------------------------------------------


def padded_sequences(hist: Histories, max_len: int, min_len: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Right-aligned [n, max_len] int64 matrix of (item + 1), 0 = padding, for users with at least
    `min_len` events. Each row holds the user's `max_len` most recent events, oldest first.

    Returns (sequences, user ids of the rows). Vectorised: no Python loop over users.
    """
    lens = hist.lengths()
    users = np.flatnonzero(lens >= min_len)
    out = np.zeros((len(users), max_len), dtype=np.int64)
    if len(users) == 0:
        return out, users
    row_of_user = np.full(len(lens), -1, dtype=np.int64)
    row_of_user[users] = np.arange(len(users))
    event_user = np.repeat(np.arange(len(lens)), lens)
    pos = np.arange(len(hist.items)) - np.repeat(hist.indptr[:-1], lens)  # 0 = oldest
    from_end = np.repeat(lens, lens) - 1 - pos  # 0 = most recent
    keep = (row_of_user[event_user] >= 0) & (from_end < max_len)
    out[row_of_user[event_user[keep]], max_len - 1 - from_end[keep]] = hist.items[keep].astype(np.int64) + 1
    return out, users


def item_log_frequency(ds: Dataset, upto: int) -> np.ndarray:
    """log of each item's share of the interactions, floored so unseen items stay finite."""
    counts = ds.item_counts(upto).astype(np.float64)
    p = (counts + 1.0) / (counts.sum() + len(counts))
    return np.log(p).astype(np.float32)


# --------------------------------------------------------------------------------------
# in-training validation: the real evaluator, on a torch-backed scorer
# --------------------------------------------------------------------------------------


class TorchScorer(Recommender):
    """Adapts a function `score(batch) -> ndarray [B, n_items]` to the Recommender interface, so
    the in-training validation uses the same evaluator (same exclusion of seen items, same metric
    code) as the final run. The final numbers still come from the exported serving model."""

    name = "torch"
    family = "neural"

    def __init__(self, fn: Callable[[HistoryBatch], np.ndarray], n_items: int, label: str = "torch") -> None:
        super().__init__()
        self._fn = fn
        self.n_items = n_items
        self.name = label

    def fit(self, ds: Dataset, upto: int = 0) -> TorchScorer:
        return self

    def score(self, batch: HistoryBatch) -> np.ndarray:
        return self._fn(batch)

    def _save(self, path) -> None:  # pragma: no cover - never saved
        raise RuntimeError("TorchScorer is a training-time adapter and is not saved")

    def _load(self, path) -> None:  # pragma: no cover
        raise RuntimeError("TorchScorer is a training-time adapter and is not loaded")


def quick_validation(
    score_fn: Callable[[HistoryBatch], np.ndarray],
    ds: Dataset,
    upto: int,
    max_users: int = 5000,
    metric: str = "ndcg@10",
    seed: int = 0,
) -> float:
    """Validation metric for the period right after `upto` (VAL when fitting on TRAIN).

    Only ever called with upto=TRAIN: when the model is refitted on TRAIN+VAL there is nothing
    left to stop on except the test period, which is not looked at during training.
    """
    assert upto == TRAIN, "early stopping is only allowed against the validation period"
    cfg = EvalConfig(split=VAL, ks=(10,), max_users=max_users, n_boot=0, seed=seed, batch_size=512)
    return float(evaluate(TorchScorer(score_fn, ds.n_items), ds, cfg).metrics[metric]["value"])


def validation_hook(
    score_fn: Callable[[HistoryBatch], np.ndarray],
    ds: Dataset,
    upto: int,
    validate: bool,
    max_users: int,
    seed: int,
) -> Callable[[], float] | None:
    """The callable an EpochLoop validates with, or None when the fit must not look at later data."""
    if not validate:
        return None
    return partial(quick_validation, score_fn, ds, upto, max_users=max_users, seed=seed)


@dataclass
class FitReport:
    """What a trainer hands back next to the serving model."""

    epochs_run: int = 0
    best_epoch: int = 0
    best_metric: float | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    seconds: float = 0.0
    device: str = "cpu"
    parity_max_abs_diff: float | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "epochs_run": self.epochs_run,
            "best_epoch": self.best_epoch,
            "best_metric": self.best_metric,
            "history": self.history,
            "seconds": round(self.seconds, 1),
            "device": self.device,
            "parity_max_abs_diff": self.parity_max_abs_diff,
        }


class EpochLoop:
    """Runs epochs, validates every `eval_every` epochs when a validation hook is given, keeps the
    best weights, and stops after `patience` evaluations without improvement.

    With no validation hook (the TRAIN+VAL refit) it runs exactly `epochs` epochs and keeps the
    last weights: the number of epochs was chosen on the validation period beforehand.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        epochs: int,
        validate: Callable[[], float] | None = None,
        eval_every: int = 1,
        patience: int = 3,
        label: str = "model",
        max_seconds: float | None = None,
    ) -> None:
        self.model = model
        self.epochs = epochs
        self.validate = validate
        self.eval_every = max(1, eval_every)
        self.patience = patience
        self.label = label
        self.max_seconds = max_seconds
        self.report = FitReport()
        self._best_state: dict[str, torch.Tensor] | None = None

    def run(self, train_one_epoch: Callable[[int], float]) -> FitReport:
        t0 = time.time()
        stale = 0
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            loss = train_one_epoch(epoch)
            self.report.epochs_run = epoch
            entry: dict[str, Any] = {"epoch": epoch, "loss": round(float(loss), 5)}
            stop = False
            if self.validate is not None and (epoch % self.eval_every == 0 or epoch == self.epochs):
                self.model.eval()
                value = self.validate()
                entry["val"] = round(value, 6)
                if self.report.best_metric is None or value > self.report.best_metric:
                    self.report.best_metric, self.report.best_epoch, stale = value, epoch, 0
                    self._best_state = copy.deepcopy(
                        {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
                    )
                else:
                    stale += 1
                    stop = stale >= self.patience
            entry["seconds"] = round(time.time() - t0, 1)
            self.report.history.append(entry)
            log(
                f"{self.label} epoch {epoch}: loss={entry['loss']:.4f}"
                + (f" val={entry['val']:.4f}" if "val" in entry else "")
                + f" ({entry['seconds']:.0f}s)"
            )
            if not np.isfinite(loss):
                raise FloatingPointError(f"{self.label}: loss became {loss} at epoch {epoch}")
            if stop:
                log(f"{self.label}: no improvement for {self.patience} evaluations, stopping")
                break
            if self.max_seconds is not None and time.time() - t0 > self.max_seconds:
                log(f"{self.label}: time budget of {self.max_seconds:.0f}s reached, stopping")
                break
        if self.validate is None:
            self.report.best_epoch = self.report.epochs_run
        elif self._best_state is not None:
            self.model.load_state_dict(self._best_state)
        self.report.seconds = time.time() - t0
        self.model.eval()
        return self.report


def batches(n: int, batch_size: int, rng: np.random.Generator, shuffle: bool = True):
    order = rng.permutation(n) if shuffle else np.arange(n)
    for start in range(0, n, batch_size):
        yield order[start : start + batch_size]
