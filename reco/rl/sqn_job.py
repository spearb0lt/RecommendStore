"""Train a batch of SQN models from a job directory. Needs PyTorch. Run by `reco.rl.jobs`.

    python -m reco.rl.sqn_job <job_dir>

The job directory holds `data.npz` (the interactions and one reward vector per fit) and `job.json`
(what to fit). Every fit is exported to `<job_dir>/models/<label>` (and `<label>_q` for the Q-head)
together with the PyTorch reference scores and a report. ONNX Runtime is not started in this
process: the caller compares the exported model with the reference.

Why a separate process. Training in a short-lived worker means a crash costs one fit, not a whole
experiment: the caller runs the job again and the worker continues with the fits that are missing.
It also keeps torch (which commits a few gigabytes on Windows even without a GPU) out of the process
that runs the simulator.

The crash that prompted this, measured on the development laptop on 2026-12-25 (torch 2.14.1+cu126,
Windows): with the environment variable `CUDA_VISIBLE_DEVICES=-1`, `backward()` dies with an access
violation, in a three-line training loop of a linear layer as much as in a GRU (28 of 28 runs
across layer types), while forward passes under `no_grad` run. With the variable unset or
empty the same loops ran 14 of 14 times. Earlier in the day the crash was intermittent, which is why
it looked random. So: to keep a run off the GPU, pass `device="cpu"`; do not set
`CUDA_VISIBLE_DEVICES=-1`. Why that value breaks autograd in this build was not investigated.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from reco.eval.metrics import intra_list_diversity
from reco.rl import preset_eval as pe
from reco.rl.sqn import Dual, SQNFit, fit_sqn


def _validator(states: np.ndarray, items: np.ndarray, exclude_seen: bool, metric: str = "ndcg@10"):
    def validate(score_fn) -> float:
        return pe.hit_and_ndcg(pe.target_ranks(score_fn, states, items, exclude_seen))[metric]

    return validate


def _diversity_measure(states: np.ndarray, cat_l1: np.ndarray, k: int):
    def measure(score_fn) -> float:
        return float(intra_list_diversity(cat_l1[pe.top_lists(score_fn, states, k)]).mean())

    return measure


def run_fits(
    n_items: int,
    data: dict[str, np.ndarray],
    fits: list[dict[str, Any]],
    device: str | None = None,
    check_parity: bool = True,
    verbose: bool = True,
) -> dict[str, SQNFit]:
    """Fit every spec in `fits` on the shared interactions in `data`.

    data  state, item, last; optionally val_state, val_item (validation), div_state, cat_l1 (the
          states and categories the diversity constraint is measured on); and one array per fit
          named by its `reward` key (and `bonus` key)
    fits  dictionaries with label, params, reward, and optionally bonus, dual {floor, step, k},
          seed, patience, validate (bool), exclude_seen
    """
    out: dict[str, SQNFit] = {}
    for spec in fits:
        validate = None
        if spec.get("validate") and "val_state" in data:
            validate = _validator(data["val_state"], data["val_item"], bool(spec.get("exclude_seen", True)))
        dual = None
        if spec.get("dual"):
            d = spec["dual"]
            measure = _diversity_measure(data["div_state"], data["cat_l1"], int(d.get("k", 10)))
            dual = Dual(floor=float(d["floor"]), measure=measure, step=float(d.get("step", 5.0)))
        out[spec["label"]] = fit_sqn(
            n_items,
            data["state"],
            data["item"],
            data[spec["reward"]],
            data["last"],
            spec.get("params"),
            bonus=data[spec["bonus"]] if spec.get("bonus") else None,
            dual=dual,
            validate=validate,
            patience=spec.get("patience"),
            label=spec["label"],
            device=device,
            seed=int(spec.get("seed", 0)),
            max_seconds=spec.get("max_seconds"),
            verbose=verbose,
            check_parity=check_parity,
        )
    return out


def run_job(job_dir: Path) -> None:
    """Fit what `job.json` asks for. A fit whose model directory already exists is skipped, so a job
    that died part-way can be run again and continues where it stopped."""
    job_dir = Path(job_dir)
    job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    with np.load(job_dir / "data.npz", allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    models = job_dir / "models"
    for spec in job["fits"]:
        label = spec["label"]
        if (models / f"{label}.report.json").is_file():
            continue
        fit = run_fits(
            int(job["n_items"]),
            data,
            [spec],
            job.get("device"),
            check_parity=False,
            verbose=job.get("verbose", True),
        )[label]
        fit.model.save(models / label)
        if fit.q_model is not None:
            fit.q_model.save(models / f"{label}_q")
        if fit.reference is not None:
            np.savez(models / f"{label}.reference.npz", states=fit.check_states, scores=fit.reference)
        with (models / f"{label}.report.json").open(
            "w", encoding="utf-8", newline="\n"
        ) as fh:  # written last
            json.dump(fit.report, fh, indent=1, default=float)


if __name__ == "__main__":
    run_job(Path(sys.argv[1]))
