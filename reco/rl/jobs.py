"""Run the PyTorch trainers of this package in a worker process. NumPy only on this side.

`fit_models` writes a job directory, runs `python -m reco.rl.sqn_job` on it, loads the exported
models with the serving classes and checks each against the PyTorch reference scores the worker
saved. The caller never imports torch, so the process that runs the simulator stays small (see the
note in `reco.rl.sqn_job`). With `isolate=False` the fits run in this process instead, which is what
the Colab notebook does.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from reco.models.base import HistoryBatch
from reco.models.onnx_models import SequenceEncoderModel

# Raised when the trainer changes what a fit computes, so that results saved by an older trainer are
# run again instead of read back (it is part of the settings a saved result is compared on).
# 2 (2027-01-01): `sqn_losses` left the copy that evaluates the target in evaluation mode, so from the
# first batch that updated the other copy on, both were trained without dropout. Revision 1 results
# in SQN and SAC mode are fits without dropout, whatever `dropout` says; supervised fits are not
# affected.
TRAINER_REVISION = 2


@dataclass
class Fitted:
    model: SequenceEncoderModel
    q_model: SequenceEncoderModel | None
    report: dict[str, Any] = field(default_factory=dict)


def check_parity(
    model: SequenceEncoderModel, states: np.ndarray, reference: np.ndarray, atol: float = 1e-4
) -> float:
    """Largest absolute difference between the exported model and the PyTorch reference scores.

    Raises when it exceeds `atol` of the score scale: the numbers reported for a model must describe
    the exported model, which is the one that is served.
    """
    max_len = int(model.params["max_len"])
    batch = HistoryBatch(items=[row[row >= 0].astype(np.int32)[-max_len:] for row in states])
    got = model.score(batch)
    if got.shape != reference.shape:
        raise AssertionError(
            f"{model.name}: exported scores have shape {got.shape}, reference {reference.shape}"
        )
    diff = float(np.max(np.abs(got.astype(np.float64) - reference.astype(np.float64)))) if got.size else 0.0
    scale = max(1.0, float(np.max(np.abs(reference))) if reference.size else 1.0)
    if not np.isfinite(diff) or diff > atol * scale:
        raise AssertionError(
            f"{model.name}: exported model differs from PyTorch by {diff:.3g} (scale {scale:.3g})"
        )
    return diff


def _load(job_dir: Path, labels: list[str]) -> dict[str, Fitted]:
    out: dict[str, Fitted] = {}
    for label in labels:
        model = SequenceEncoderModel.load(job_dir / "models" / label)
        q_dir = job_dir / "models" / f"{label}_q"
        q_model = SequenceEncoderModel.load(q_dir) if q_dir.is_dir() else None
        report = json.loads((job_dir / "models" / f"{label}.report.json").read_text(encoding="utf-8"))
        ref = job_dir / "models" / f"{label}.reference.npz"
        if ref.is_file():
            with np.load(ref) as z:
                report["parity_max_abs_diff"] = check_parity(model, z["states"], z["scores"])
        out[label] = Fitted(model, q_model, report)
    return out


def fit_models(
    n_items: int,
    data: dict[str, np.ndarray],
    fits: list[dict[str, Any]],
    *,
    device: str | None = None,
    isolate: bool = True,
    work_dir: Path | None = None,
    verbose: bool = False,
    timeout: float | None = None,
    retries: int = 4,
    keep_dir: Path | None = None,
) -> dict[str, Fitted]:
    """Fit every spec in `fits` (see `reco.rl.sqn_job.run_fits`) and return the serving models.

    A worker that dies is started again up to `retries` times and continues with the fits that are
    missing; `worker_restarts` in each report says how often that happened.

    With `keep_dir` the job directory is that path and it outlives a failure of this call: a later
    call with the same fits and data finds the finished models there and trains only the missing
    ones. It is removed once every model has been loaded and checked. Use it for jobs of hours.
    """
    labels = [f["label"] for f in fits]
    if not isolate:
        from reco.rl.sqn_job import run_fits

        fitted = run_fits(n_items, data, fits, device, check_parity=True, verbose=verbose)
        return {label: Fitted(f.model, f.q_model, f.report) for label, f in fitted.items()}

    job = {"n_items": int(n_items), "fits": fits, "device": device, "verbose": verbose}
    if keep_dir is not None:
        job["data_sha256"] = _data_digest(data)
        job_dir = Path(keep_dir)
        job_file = job_dir / "job.json"
        same = job_file.is_file() and json.loads(job_file.read_text(encoding="utf-8")) == json.loads(
            json.dumps(job)
        )
        if not same and job_dir.exists():
            shutil.rmtree(job_dir)  # another job's models must not be taken for this one's
        job_dir.mkdir(parents=True, exist_ok=True)
        fitted = _run_job(job_dir, job, data, labels, verbose, timeout, retries, fresh=not same)
        shutil.rmtree(job_dir, ignore_errors=True)
        return fitted
    with tempfile.TemporaryDirectory(dir=work_dir) as tmp:
        return _run_job(Path(tmp), job, data, labels, verbose, timeout, retries, fresh=True)


def _data_digest(data: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for key in sorted(data):
        arr = np.ascontiguousarray(data[key])
        h.update(f"{key}:{arr.dtype}:{arr.shape}:".encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def _run_job(
    job_dir: Path,
    job: dict[str, Any],
    data: dict[str, np.ndarray],
    labels: list[str],
    verbose: bool,
    timeout: float | None,
    retries: int,
    fresh: bool,
) -> dict[str, Fitted]:
    if fresh:
        np.savez(job_dir / "data.npz", **data)
        with (job_dir / "job.json").open("w", encoding="utf-8", newline="\n") as fh:
            json.dump(job, fh)
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    crashes = 0
    while True:
        proc = subprocess.run(
            [sys.executable, "-m", "reco.rl.sqn_job", str(job_dir)],
            env=env,
            capture_output=not verbose,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode == 0:
            break
        crashes += 1
        if crashes > retries:
            tail = "" if verbose else (proc.stderr or "")[-2000:]
            raise RuntimeError(
                f"the training worker exited with code {proc.returncode} ({crashes} attempts)\n{tail}"
            )
    fitted = _load(job_dir, labels)
    for f in fitted.values():
        f.report["worker_restarts"] = crashes
    return fitted
