"""The evaluation protocol for models trained with PyTorch.

It is the protocol of reco/eval/runner.py, with one addition for iterative training:

    1. Tune on validation. Each trial fits on TRAIN and stops on the validation period (the same
       15,000 validation users the classical models were tuned on). The trial also fixes the number
       of epochs.
    2. Report the validation row from the best trial's exported serving model.
    3. Refit on TRAIN+VAL with the chosen settings for the chosen number of epochs. Nothing is
       stopped on, because the only later data is the test period.
    4. Score the test period once with the exported serving model and save that model for serving.

Every number written to the leaderboard comes from the exported model (ONNX or plain arrays), never
from the PyTorch module.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from typing import Any

import numpy as np
import yaml

from reco import config
from reco.data.store import TEST, TRAIN, VAL, Dataset
from reco.eval import tracking
from reco.eval.runner import EVAL_DIR, MODEL_DIR, MODEL_TRAIN_DIR, _plain, evaluate_and_save
from reco.eval.zoo import _choice, _log_uniform, _uniform
from reco.models.base import Recommender
from reco.train.common import FitReport, log
from reco.train.multvae import MULTVAE_DEFAULTS, fit_multvae
from reco.train.pooled import BPR_DEFAULTS, LIGHTGCN_DEFAULTS, fit_bpr, fit_lightgcn
from reco.train.semantic import SEMANTIC_DEFAULTS, fit_semantic
from reco.train.sequential import GRU4REC_DEFAULTS, HSTU_DEFAULTS, SASREC_DEFAULTS, fit_sequential
from reco.train.twotower import TWOTOWER_DEFAULTS, fit_twotower

Fit = Callable[..., tuple[Recommender, FitReport]]


@dataclass
class NeuralEntry:
    name: str
    fit: Fit
    defaults: dict[str, Any]
    space: dict[str, Callable[[np.random.Generator], Any]] = field(default_factory=dict)
    description: str = ""
    paper: str = ""


_SEQ_SPACE = {
    "d": _choice(64, 96, 128),
    "dropout": _uniform(0.1, 0.4),
    "lr": _log_uniform(5e-4, 3e-3),
}

NEURAL: dict[str, NeuralEntry] = {
    e.name: e
    for e in (
        NeuralEntry(
            "bpr",
            fit_bpr,
            BPR_DEFAULTS,
            {"d": _choice(64, 96, 128), "reg": _log_uniform(1e-7, 1e-3), "lr": _log_uniform(5e-4, 5e-3)},
            "Pairwise ranking loss; the user is the mean of the history's item embeddings.",
            "Rendle et al., UAI 2009",
        ),
        NeuralEntry(
            "lightgcn",
            fit_lightgcn,
            LIGHTGCN_DEFAULTS,
            {"n_hops": _choice(1, 2), "reg": _log_uniform(1e-7, 1e-3), "lr": _log_uniform(5e-4, 5e-3)},
            "Embedding propagation on the user-item graph, without user-id embeddings.",
            "He et al., SIGIR 2020",
        ),
        NeuralEntry(
            "multvae",
            fit_multvae,
            MULTVAE_DEFAULTS,
            {"beta_cap": _uniform(0.05, 0.5), "dropout": _uniform(0.3, 0.6), "lr": _log_uniform(3e-4, 2e-3)},
            "Variational autoencoder over the user's item vector, multinomial likelihood.",
            "Liang et al., WWW 2018",
        ),
        NeuralEntry(
            "gru4rec",
            partial(fit_sequential, "gru4rec"),
            GRU4REC_DEFAULTS,
            {"hidden": _choice(128, 192, 256), "dropout": _uniform(0.1, 0.4), "lr": _log_uniform(5e-4, 3e-3)},
            "GRU over the history, full cross-entropy.",
            "Hidasi et al., ICLR 2016",
        ),
        NeuralEntry(
            "sasrec",
            partial(fit_sequential, "sasrec"),
            {**SASREC_DEFAULTS, "loss": "full_ce"},
            {**_SEQ_SPACE, "n_layers": _choice(1, 2, 3)},
            "Causal Transformer over the history, cross-entropy over the whole catalog.",
            "Kang & McAuley, ICDM 2018; Klenitskiy & Vasilev, RecSys 2023",
        ),
        NeuralEntry(
            "sasrec_sampled",
            partial(fit_sequential, "sasrec"),
            {**SASREC_DEFAULTS, "loss": "sampled_softmax", "n_neg": 2048, "max_targets": 16384},
            {**_SEQ_SPACE, "n_neg": _choice(1024, 2048, 4096)},
            "SASRec with a sampled softmax (uniform negatives shared by the batch).",
            "Kang & McAuley, ICDM 2018",
        ),
        NeuralEntry(
            "sasrec_gbce",
            partial(fit_sequential, "sasrec"),
            {**SASREC_DEFAULTS, "loss": "gbce", "n_neg": 256, "gbce_t": 0.75, "max_targets": 8192},
            {**_SEQ_SPACE, "gbce_t": _uniform(0.5, 0.95), "n_neg": _choice(128, 256)},
            "SASRec with generalised binary cross-entropy (gSASRec).",
            "Petrov & Macdonald, RecSys 2023",
        ),
        NeuralEntry(
            "hstu",
            partial(fit_sequential, "hstu"),
            {**HSTU_DEFAULTS, "loss": "full_ce"},
            {**_SEQ_SPACE, "n_layers": _choice(2, 4)},
            "HSTU layers (pointwise attention gated by the input, no softmax, no feed-forward) in "
            "place of SASRec's, with the same inputs and loss.",
            "Zhai et al., ICML 2024",
        ),
        NeuralEntry(
            "twotower",
            fit_twotower,
            TWOTOWER_DEFAULTS,
            {
                "temperature": _log_uniform(0.03, 0.2),
                "id_dropout": _uniform(0.0, 0.4),
                "lr": _log_uniform(5e-4, 3e-3),
            },
            "User and item towers, in-batch softmax with logQ correction, content features for cold items.",
            "Yi et al., RecSys 2019",
        ),
        NeuralEntry(
            "semantic_ids",
            fit_semantic,
            SEMANTIC_DEFAULTS,
            {
                "dropout": _uniform(0.05, 0.3),
                "lr": _log_uniform(3e-4, 2e-3),
                "enc_layers": _choice(2, 4),
                "dec_layers": _choice(2, 4),
            },
            "Generative retrieval: an encoder-decoder writes the next item's semantic ID "
            "(residual k-means codes of its text embedding), beam search over real items.",
            "Rajput et al., NeurIPS 2023 (TIGER); residual k-means as in arXiv 2507.22224 (GRID)",
        ),
    )
}


def _fit_served(
    name: str,
    ds: Dataset,
    chosen: dict[str, Any],
    note: str,
    eval_users: int | None,
    seed: int,
    device: str | None,
    save_model: bool,
) -> tuple[Recommender, FitReport, Any, float]:
    """Steps 3 and 4: fit on TRAIN+VAL for the chosen epochs, score the test period, save."""
    entry = NEURAL[name]
    t0 = time.time()
    final, final_report = entry.fit(ds, VAL, chosen, label=name, validate=False, seed=seed, device=device)
    fit_s = time.time() - t0
    test = evaluate_and_save(final, ds, TEST, round(fit_s, 1), notes=note, max_users=eval_users)
    log(
        f"{name} test: ndcg@10={test.metrics['ndcg@10']['value']:.4f} recall@10={test.metrics['recall@10']['value']:.4f} "
        f"cov@10={test.metrics['coverage@10']['value']:.3f} ({fit_s:.0f}s fit)"
    )
    final.meta.update(
        trained_upto="val",
        dataset_version=ds.version,
        description=entry.description,
        paper=entry.paper,
        test_ndcg10=test.metrics["ndcg@10"]["value"],
    )
    if save_model:
        final.save(MODEL_DIR / name)
    return final, final_report, test, fit_s


def train_and_evaluate(
    name: str,
    ds: Dataset,
    trials: int = 1,
    max_minutes: float | None = None,
    eval_users: int | None = 50000,
    tune_users: int = 15000,
    seed: int = 0,
    device: str | None = None,
    save_model: bool = True,
) -> dict[str, Any]:
    """Run the four steps in the module docstring for one model. Returns a summary."""
    entry = NEURAL[name]
    rng = np.random.default_rng(seed)
    budget = None if max_minutes is None else max_minutes * 60.0
    best: tuple[Recommender, FitReport, dict[str, Any]] | None = None
    tried: list[dict[str, Any]] = []
    for t in range(max(1, trials)):
        overrides = {} if t == 0 else {k: sampler(rng) for k, sampler in entry.space.items()}
        params = {**entry.defaults, **overrides}
        try:
            model, report = entry.fit(
                ds,
                TRAIN,
                params,
                label=name,
                validate=True,
                seed=seed,
                device=device,
                val_users=tune_users,
                max_seconds=budget,
            )
        except (RuntimeError, FloatingPointError) as exc:  # out of memory or a diverged sample
            log(f"train {name} trial {t}: failed ({type(exc).__name__}: {str(exc)[:200]})")
            continue
        tried.append(
            {
                "trial": t,
                "params": _plain(params),
                "ndcg@10": report.best_metric,
                "best_epoch": report.best_epoch,
                "epochs_run": report.epochs_run,
                "seconds": round(report.seconds, 1),
            }
        )
        log(
            f"train {name} trial {t}: ndcg@10={report.best_metric:.4f} at epoch {report.best_epoch} "
            f"({report.seconds:.0f}s) {overrides}"
        )
        if best is None or (report.best_metric or 0.0) > (best[1].best_metric or 0.0):
            best = (model, report, params)
    assert best is not None, f"every trial failed for {name}"
    val_model, val_report, params = best
    chosen = {**params, "epochs": int(val_report.best_epoch)}

    cfg_path = config.CONFIGS / "models" / f"{name}.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "model": name,
                "params": _plain(chosen),
                "selected_by": "ndcg@10 on validation",
                "validation_score": float(val_report.best_metric or 0.0),
                "trials": len(tried),
                "dataset_version": ds.version,
            },
            sort_keys=False,
        )
    )
    (EVAL_DIR / "tuning").mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "tuning" / f"{name}.json").write_text(
        json.dumps(
            {
                "model": name,
                "metric": "ndcg@10",
                "n_trials": len(tried),
                "budget": trials,
                "eval_users": tune_users,
                "trials": tried,
                "tuned_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "dataset_version": ds.version,
            },
            indent=2,
            default=float,
        )
    )

    note = (
        f"{len(tried)} tuning trial(s); {val_report.best_epoch} epochs chosen on validation; "
        f"trained on {val_report.device}"
    )
    val = evaluate_and_save(
        val_model, ds, VAL, round(val_report.seconds, 1), notes=note, max_users=eval_users
    )
    log(
        f"{name} val : ndcg@10={val.metrics['ndcg@10']['value']:.4f} recall@10={val.metrics['recall@10']['value']:.4f}"
    )
    if save_model:  # the training-period model: the ranker's features must not see validation
        val_model.meta.update(trained_upto="train", dataset_version=ds.version)
        val_model.save(MODEL_TRAIN_DIR / name)
    del val_model, best

    final, final_report, test, fit_s = _fit_served(
        name, ds, chosen, note, eval_users=eval_users, seed=seed, device=device, save_model=save_model
    )
    summary = {
        "model": name,
        "params": _plain(chosen),
        "val": {k: v["value"] for k, v in val.metrics.items()},
        "test": {k: v["value"] for k, v in test.metrics.items()},
        "fit_seconds": round(fit_s, 1),
        "parity_max_abs_diff": final_report.parity_max_abs_diff,
        "trials": tried,
    }
    tracking.log_run(
        name,
        params=chosen,
        metrics={f"val_{k}": v for k, v in summary["val"].items()}
        | {f"test_{k}": v for k, v in summary["test"].items()},
        tags={"family": final.family, "dataset_version": ds.version, "stage": "final"},
    )
    return summary


def refit_training_period(
    name: str,
    ds: Dataset,
    eval_users: int | None = 50000,
    seed: int = 0,
    device: str | None = None,
) -> dict[str, Any]:
    """Fit `name` on the training period with the settings in its config file and save that model.

    `train_and_evaluate` saves two models: the served one (fitted up to validation) and the
    training-period one the ranker's features and the validation studies read. This rebuilds only
    the second, for a tuned model whose training-period copy is missing (it was tuned on another
    machine and that folder did not come back). It runs the epochs the tuning chose, scores the
    validation period and never reads the test period; the served model and the test row stay as
    they are. The validation row it writes is this fit's, not the tuning fit's: same settings and
    seed, but a different run.
    """
    entry = NEURAL[name]
    cfg_path = config.CONFIGS / "models" / f"{name}.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    if cfg.get("dataset_version") != ds.version:
        raise ValueError(
            f"{cfg_path.name} was chosen on dataset {cfg.get('dataset_version')}, this is {ds.version}"
        )
    params = {**entry.defaults, **cfg["params"]}
    model, report = entry.fit(ds, TRAIN, params, label=name, validate=False, seed=seed, device=device)
    note = (
        f"{cfg.get('trials', 1)} tuning trial(s); {params['epochs']} epochs chosen on validation; "
        f"training-period model fitted again from the saved settings on {report.device}"
    )
    val = evaluate_and_save(model, ds, VAL, round(report.seconds, 1), notes=note, max_users=eval_users)
    log(
        f"{name} val (refit): ndcg@10={val.metrics['ndcg@10']['value']:.4f} "
        f"recall@10={val.metrics['recall@10']['value']:.4f}; tuning had {cfg.get('validation_score')}"
    )
    model.meta.update(trained_upto="train", dataset_version=ds.version)
    model.save(MODEL_TRAIN_DIR / name)
    return {
        "model": name,
        "epochs": int(params["epochs"]),
        "val": {k: v["value"] for k, v in val.metrics.items()},
        "tuning_validation_score": cfg.get("validation_score"),
        "fit_seconds": round(report.seconds, 1),
    }


def refit_from_settings(
    name: str,
    ds: Dataset,
    eval_users: int | None = 50000,
    seed: int = 0,
    device: str | None = None,
    replace: bool = False,
) -> dict[str, Any]:
    """Fit both copies of `name` from the settings in its config file, without a search.

    This is how a second machine checks a tuned model: the settings and the number of epochs are
    the ones the search chose and the repository records, so two fits stand in for the search's
    many. The training-period copy is fitted and scored on validation (`refit_training_period`),
    then the served copy is fitted on TRAIN+VAL and scored on the test period, as steps 3 and 4
    of the protocol do. No tuning record is written, because nothing was searched.

    It reads the test period, so it refuses where a test row of this model already exists: that
    checkout has had its one read, and a second fit would replace the row the release reports
    with another run's. `replace` is for a checkout whose row is known to be a leftover.
    """
    row = EVAL_DIR / "test" / f"{name}.json"
    if row.exists() and not replace:
        raise FileExistsError(
            f"{row} exists: this checkout has read the test period for {name} already. "
            "The refit is for a clean clone; pass replace to overwrite a leftover row."
        )
    first = refit_training_period(name, ds, eval_users=eval_users, seed=seed, device=device)
    cfg = yaml.safe_load((config.CONFIGS / "models" / f"{name}.yaml").read_text())
    chosen = {**NEURAL[name].defaults, **cfg["params"]}
    note = (
        f"{cfg.get('trials', 1)} tuning trial(s); {chosen['epochs']} epochs chosen on validation; "
        "both copies fitted again from the saved settings, no search"
    )
    _, final_report, test, fit_s = _fit_served(
        name, ds, chosen, note, eval_users=eval_users, seed=seed, device=device, save_model=True
    )
    return {
        "model": name,
        "params": _plain(chosen),
        "val": first["val"],
        "test": {k: v["value"] for k, v in test.metrics.items()},
        "fit_seconds": round(fit_s, 1),
        "parity_max_abs_diff": final_report.parity_max_abs_diff,
        "trials": [],
        "refit_from_settings": {
            "trials_of_the_search": cfg.get("trials", 1),
            "tuning_validation_score": cfg.get("validation_score"),
        },
    }
