"""Tune on validation, evaluate on test, save the artifact that was evaluated.

The rule that keeps the numbers honest:

    tune        fit on TRAIN, score on VAL                      (many trials, VAL users subsampled)
    final       fit on TRAIN + VAL with the chosen parameters   (one fit)
    report      score that same fitted model on TEST            (read once)
    serve       save that same fitted model                     (the served artifact IS the evaluated one)
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from reco import config
from reco.data.store import TEST, TRAIN, VAL, Dataset
from reco.eval import tracking
from reco.eval.evaluator import EvalConfig, EvalResult, evaluate
from reco.eval.zoo import ZOO
from reco.models.base import Recommender

EVAL_DIR = config.ARTIFACTS / "eval"
MODEL_DIR = config.ARTIFACTS / "models"
# The same models fitted on the training period only. The ranker is trained on validation-period
# labels, so its candidate features have to come from models that never saw that period.
MODEL_TRAIN_DIR = config.ARTIFACTS / "models_train"
LAB_DIR = config.ARTIFACTS / "lab"


def _log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def tune(
    name: str, ds: Dataset, n_trials: int = 10, max_users: int = 15000, seed: int = 0, metric: str = "ndcg@10"
) -> dict[str, Any]:
    """Random search on the validation period. Trial 0 is always the defaults."""
    entry = ZOO[name]
    cfg = EvalConfig(split=VAL, ks=(10,), max_users=max_users, n_boot=0, seed=seed)
    rng = np.random.default_rng(seed)
    trials: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    n = 1 if not entry.space else n_trials
    for t in range(n):
        overrides = {} if t == 0 else {k: sampler(rng) for k, sampler in entry.space.items()}
        t0 = time.time()
        try:
            model = entry.cls(**{**entry.defaults, **overrides})
            model.name = name
            model.fit(ds, upto=TRAIN)
            value = evaluate(model, ds, cfg).metrics[metric]["value"]
        except Exception as exc:  # a bad sample must not kill the search
            _log(f"tune {name} trial {t}: failed ({type(exc).__name__}: {exc})")
            continue
        trial = {
            "trial": t,
            "params": {**entry.defaults, **overrides},
            metric: value,
            "seconds": round(time.time() - t0, 1),
        }
        trials.append(trial)
        if best is None or value > best[metric]:
            best = trial
        _log(f"tune {name} trial {t}: {metric}={value:.4f} ({trial['seconds']}s) {overrides}")
    assert best is not None, f"every trial failed for {name}"
    out = {
        "model": name,
        "metric": metric,
        "n_trials": len(trials),
        "budget": n_trials,
        "eval_users": max_users,
        "best": best,
        "trials": trials,
        "tuned_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset_version": ds.version,
    }
    path = config.CONFIGS / "models" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            {
                "model": name,
                "params": _plain(best["params"]),
                "selected_by": f"{metric} on validation",
                "validation_score": float(best[metric]),
                "trials": len(trials),
                "dataset_version": ds.version,
            },
            sort_keys=False,
        )
    )
    (EVAL_DIR / "tuning").mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "tuning" / f"{name}.json").write_text(json.dumps(out, indent=2, default=float))
    return out


def _plain(d: dict[str, Any]) -> dict[str, Any]:
    return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in d.items()}


def _finite(metrics: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Drop metrics whose value is not a finite number, and null out non-finite interval bounds.

    Browsers reject NaN in JSON, and the API schema requires `value` to be a real number.
    """
    out: dict[str, dict[str, Any]] = {}
    for name, m in metrics.items():
        value = m.get("value")
        if value is None or not np.isfinite(value):
            continue
        out[name] = {
            "value": float(value),
            **{
                b: (float(m[b]) if m.get(b) is not None and np.isfinite(m[b]) else None)
                for b in ("ci_low", "ci_high")
            },
        }
    return out


def save_result(
    result: EvalResult,
    fit_seconds: float | None,
    params: dict[str, Any],
    trained_on: str = "amazon_reviews",
    notes: str | None = None,
) -> Path:
    doc = result.to_json()
    doc["metrics"] = _finite(doc["metrics"])
    doc["slices"] = {k: _finite(v) for k, v in doc["slices"].items()}
    doc.update(
        fit_seconds=fit_seconds,
        params=_plain(params),
        trained_on=trained_on,
        notes=notes,
        evaluated_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    path = EVAL_DIR / result.split / f"{result.model}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, default=float))
    return path


def evaluate_and_save(
    model: Recommender,
    ds: Dataset,
    split: int,
    fit_seconds: float | None = None,
    trained_on: str = "amazon_reviews",
    notes: str | None = None,
    max_users: int | None = None,
    n_boot: int = 300,
) -> EvalResult:
    result = evaluate(model, ds, EvalConfig(split=split, max_users=max_users, n_boot=n_boot))
    save_result(result, fit_seconds, model.params, trained_on=trained_on, notes=notes)
    return result


def run_final(
    name: str, ds: Dataset, also_val: bool = True, save_model: bool = True, max_users: int | None = None
) -> dict[str, EvalResult]:
    """Fit with tuned parameters, report VAL (fit on TRAIN) and TEST (fit on TRAIN+VAL), save the TEST model."""
    entry = ZOO[name]
    out: dict[str, EvalResult] = {}
    if also_val:
        model = entry.build()
        t0 = time.time()
        model.fit(ds, upto=TRAIN)
        fit_s = time.time() - t0
        out["val"] = evaluate_and_save(model, ds, VAL, fit_seconds=round(fit_s, 1), max_users=max_users)
        if save_model:
            model.meta.update(trained_upto="train", dataset_version=ds.version)
            model.save(MODEL_TRAIN_DIR / name)
        _log(
            f"{name} val : ndcg@10={out['val'].metrics['ndcg@10']['value']:.4f} recall@10={out['val'].metrics['recall@10']['value']:.4f}"
        )
    model = entry.build()
    t0 = time.time()
    model.fit(ds, upto=VAL)
    fit_s = time.time() - t0
    out["test"] = evaluate_and_save(model, ds, TEST, fit_seconds=round(fit_s, 1), max_users=max_users)
    _log(
        f"{name} test: ndcg@10={out['test'].metrics['ndcg@10']['value']:.4f} recall@10={out['test'].metrics['recall@10']['value']:.4f} "
        f"cov@10={out['test'].metrics['coverage@10']['value']:.3f} ({fit_s:.0f}s fit)"
    )
    if save_model:
        model.meta.update(
            trained_upto="val",
            dataset_version=ds.version,
            description=entry.description,
            paper=entry.paper,
            test_ndcg10=out["test"].metrics["ndcg@10"]["value"],
        )
        model.save(MODEL_DIR / name)
    tracking.log_run(
        name,
        params=model.params,
        metrics={f"{split}_{k}": v["value"] for split, res in out.items() for k, v in res.metrics.items()},
        tags={"family": model.family, "dataset_version": ds.version, "stage": "final"},
    )
    return out


def build_leaderboard(ds_version: str, split_note: str) -> dict[str, Path]:
    """Collect per-model result files into the documents the Lab reads."""
    LAB_DIR.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for split in ("val", "test"):
        rows = []
        for path in sorted((EVAL_DIR / split).glob("*.json")):
            doc = json.loads(path.read_text())
            rows.append(
                {
                    "model": doc["model"],
                    "family": doc["family"],
                    "split": split,
                    "metrics": doc["metrics"],
                    "slices": doc["slices"],
                    "trained_on": doc.get("trained_on", "amazon_reviews"),
                    "n_users": doc["n_users"],
                    "fit_seconds": doc.get("fit_seconds"),
                    "notes": doc.get("notes"),
                }
            )
        rows.sort(key=lambda r: -r["metrics"].get("ndcg@10", {}).get("value", 0.0))
        out = {
            "dataset_version": ds_version,
            "split_note": split_note,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "rows": rows,
        }
        target = LAB_DIR / f"leaderboard_{split}.json"
        target.write_text(json.dumps(out, indent=2, default=float))
        written[split] = target
    return written
