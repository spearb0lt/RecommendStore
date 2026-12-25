"""Evaluation of the multi-task ranker and its Lab document. No PyTorch here.

    fit_lightgbm       the tree baseline: one LightGBM binary classifier per stage, all rows
    evaluate_source    metrics of every model on the test period, per stage, with cluster-bootstrap
                       intervals and paired differences against the multi-task model
    lab_doc            artifacts/lab/multitask.json (kind `multitask`), from the saved results of
                       whichever sources have been run

Every stage is scored over the whole entry space (all impressions, or all product views): the label
of stage k is "the row reached stage k", and the prediction is the model's probability of that. For
the purchase stage this is the pCTCVR of the ESMM paper. Results on simulated logs are marked
simulated in the result file and in every section of the document that shows them.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from reco import config
from reco.rank import multitask_metrics as mm
from reco.rank.multitask_data import TEST, TRAIN, VAL, FunnelData, data_dir, write_json

LAB_KIND = "multitask"
SIMULATED_LABEL = "Simulated data"  # the same text as reco.sim.SIMULATED_LABEL
REFERENCE = "multitask"
FLOOR = "base_rate"
ORACLE = "oracle"
LABELS = {
    "multitask": "Multi-task (cross + MMoE + chain)",
    "no_cross": "Multi-task without cross layers",
    "shared_bottom": "Multi-task with one expert",
    "single_task": "One MLP per stage, all rows",
    "conditional_chain": "Conventional chain (conditional models)",
    "lightgbm": "LightGBM, one model per stage",
    FLOOR: "Base rate (constant)",
    ORACLE: "Simulator's true probability (ceiling)",
}
ORDER = tuple(LABELS)


# --------------------------------------------------------------------------------------
# the tree baseline
# --------------------------------------------------------------------------------------


def fit_lightgbm(
    data: FunnelData, threads: int = 4, seed: int = 0, rounds: int = 2000, patience: int = 50
) -> tuple[np.ndarray, dict[str, Any]]:
    """One binary classifier per stage on the entire space, with the same protocol as the neural
    models: rounds chosen by early stopping on VAL (fit on TRAIN), then a refit on TRAIN + VAL.

    Returns the predictions for every row, [n, T], and a report. Settings are fixed defaults, not tuned.
    """
    import lightgbm as lgb

    params = {
        "objective": "binary",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 100,
        "feature_fraction": 0.9,
        "lambda_l2": 1.0,
        "cat_smooth": 10.0,
        "verbose": -1,
        "num_threads": threads,
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
    }
    spec = data.spec
    cats = list(range(spec.n_cat))
    tr, va = data.rows(TRAIN), data.rows(VAL)
    both = data.rows(TRAIN, VAL)
    out = np.zeros((len(data), data.n_tasks), dtype=np.float32)
    report: dict[str, Any] = {"params": params, "stages": {}}
    t0 = time.time()
    for k, task in enumerate(spec.tasks):
        y = data.y[:, k]

        def dataset(rows: np.ndarray, labels: np.ndarray = y) -> Any:
            return lgb.Dataset(
                data.x[rows], labels[rows], feature_name=spec.feature_names, categorical_feature=cats
            )

        train_set = dataset(tr)
        booster = lgb.train(
            params,
            train_set,
            num_boost_round=rounds,
            valid_sets=[lgb.Dataset(data.x[va], y[va], reference=train_set)],
            callbacks=[lgb.early_stopping(patience, verbose=False)],
        )
        best = int(booster.best_iteration or rounds)
        final = lgb.train(params, dataset(both), num_boost_round=best)
        out[:, k] = final.predict(data.x)
        gain = final.feature_importance("gain")
        top = np.argsort(-gain)[:5]
        report["stages"][task] = {
            "rounds": best,
            "top_features_by_gain": [
                {"feature": spec.feature_names[j], "share": float(gain[j] / max(gain.sum(), 1e-12))}
                for j in top
            ],
        }
    report["seconds"] = round(time.time() - t0, 1)
    return out, report


# --------------------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------------------


def _explained(truth: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> float:
    """1 - sum (p - q)^2 / sum (q - mean q)^2: the share of the variance of the true probability q
    that the prediction accounts for. 1 is perfect, 0 is the best constant, below 0 is worse than it."""
    w = np.ones(len(truth)) if w is None else w
    q = truth.astype(np.float64)
    mean = (w * q).sum() / w.sum()
    spread = (w * (q - mean) ** 2).sum()
    return float(1.0 - (w * (p - q) ** 2).sum() / spread) if spread > 0 else float("nan")


def _explained_ci(truth, p, groups, n_boot: int, seed: int) -> dict[str, float]:
    _, gid = np.unique(groups, return_inverse=True)
    n_groups = int(gid.max()) + 1
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)[gid].astype(np.float64)
        draws[b] = _explained(truth, p, w)
    lo, hi = np.quantile(draws, [0.025, 0.975]) if n_boot else (np.nan, np.nan)
    return {"value": _explained(truth, p), "ci_low": float(lo), "ci_high": float(hi)}


def evaluate_source(
    data: FunnelData,
    preds: dict[str, np.ndarray],
    conditional: dict[str, np.ndarray] | None = None,
    training: dict[str, Any] | None = None,
    n_boot: int = 300,
    seed: int = 0,
    seeds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score every model on the test period, stage by stage, over the whole entry space.

    preds        name -> [n, T] probabilities over the entry space, for ALL rows of `data`
    conditional  name -> [n, T] tower outputs (stage k given stage k - 1), for the contrast between
                 the multi-task towers and the conventional conditional models
    """
    spec = data.spec
    te = data.rows(TEST)
    fit_rows = data.rows(TRAIN, VAL)
    y = data.y[te]
    groups = data.group[te]
    base = data.y[fit_rows].mean(axis=0)
    models: dict[str, np.ndarray] = {FLOOR: np.broadcast_to(base, y.shape).astype(np.float64)}
    for name in ORDER:
        if name in preds:
            models[name] = np.asarray(preds[name][te], dtype=np.float64)
    truth = None
    if data.truth is not None:
        truth = data.truth[te].astype(np.float64)
        models[ORACLE] = truth[:, : data.n_tasks]
    reference = REFERENCE if REFERENCE in models else None

    stages: dict[str, Any] = {}
    for k, task in enumerate(spec.tasks):
        per_model = mm.evaluate(
            y[:, k],
            {name: p[:, k] for name, p in models.items()},
            groups,
            reference,
            FLOOR,
            n_boot,
            seed,
        )
        for name, row in per_model.items():
            if reference is not None and name != reference:
                row["vs_multitask"] = mm.verdict(row["delta_log_loss"])
            if truth is not None and name != ORACLE:
                row["explained"] = _explained_ci(
                    truth[:, k], models[name][:, k], groups, min(n_boot, 100), seed
                )
        stages[task] = {
            "positives": int(y[:, k].sum()),
            "rate": float(y[:, k].mean()),
            "models": per_model,
            "reliability": {
                name: mm.reliability(y[:, k], models[name][:, k])
                for name in (REFERENCE, "lightgbm", "conditional_chain")
                if name in models
            },
        }

    contrast = []
    for k in range(1, data.n_tasks):
        reached = y[:, k - 1] > 0
        row: dict[str, Any] = {
            "stage": spec.tasks[k],
            "given": spec.tasks[k - 1],
            "rows": len(y),
            "rows_reached": int(reached.sum()),
            "observed_given_reached": float(y[reached, k].mean()) if reached.any() else None,
            "models": {},
        }
        if truth is not None:
            cond_truth = truth[:, data.n_tasks + k]
            row["true_mean_all"] = float(cond_truth.mean())
            row["true_mean_reached"] = float(cond_truth[reached].mean()) if reached.any() else None
        for name in (REFERENCE, "conditional_chain"):
            if conditional is None or name not in conditional:
                continue
            c = np.asarray(conditional[name][te][:, k], dtype=np.float64)
            entry = {
                "mean_all": float(c.mean()),
                "mean_reached": float(c[reached].mean()) if reached.any() else None,
            }
            if truth is not None:
                entry["rmse_all"] = float(np.sqrt(((c - cond_truth) ** 2).mean()))
                entry["rmse_reached"] = (
                    float(np.sqrt(((c[reached] - cond_truth[reached]) ** 2).mean()))
                    if reached.any()
                    else None
                )
            row["models"][name] = entry
        contrast.append(row)

    training = training or {}
    seed_rows = []
    for name, per_stage in (seeds or {}).get("models", {}).items():
        if name not in models:
            continue
        for task in spec.tasks:
            main = stages[task]["models"][name]
            floor = stages[task]["models"][FLOOR]["log_loss"]["value"]
            losses = [main["log_loss"]["value"], *per_stage[task]["log_loss"]]
            aucs = [main["auc"]["value"], *per_stage[task]["auc"]]
            seed_rows.append(
                {
                    "model": name,
                    "stage": task,
                    "runs": len(losses),
                    "rel_log_loss": [float(v / floor) for v in losses],
                    "auc": [float(v) for v in aucs],
                }
            )
    return {
        "seed_study": {"extra_seeds": (seeds or {}).get("seeds", []), "rows": seed_rows},
        "source": spec.source,
        "simulated": spec.simulated,
        "label": SIMULATED_LABEL if spec.simulated else "Real events",
        "entry": spec.entry,
        "tasks": list(spec.tasks),
        "features": {"categorical": list(spec.cat_names), "dense": list(spec.dense_names)},
        "cardinalities": list(spec.cardinalities),
        "rows": data.summary(),
        "meta": spec.meta,
        "test_rows": len(te),
        "test_clusters": len(np.unique(groups)),
        "base_rates_fit": [float(b) for b in base],
        "n_boot": int(n_boot),
        "stages": stages,
        "conditional_contrast": contrast,
        "training": {
            k: training.get(k)
            for k in ("net", "train", "device", "torch", "seconds", "fit_seconds", "export", "lightgbm")
        },
        "epochs": _epochs(training.get("fits", {})),
        "evaluated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _epochs(fits: dict[str, Any]) -> dict[str, Any]:
    """The number of epochs each neural model was refitted for (chosen on the validation period)."""
    out: dict[str, Any] = {}
    for name, rep in fits.items():
        if "refit" in rep:
            out[name] = rep["refit"]["epochs_run"]
        else:
            out[name] = {task: r["refit"]["epochs_run"] for task, r in rep.items()}
    return out


def load_predictions(path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Predictions saved by the trainers under one source directory: (entry-space, conditional)."""
    preds: dict[str, np.ndarray] = {}
    conditional: dict[str, np.ndarray] = {}
    for file in ("predictions_torch.npz", "predictions_lightgbm.npz"):
        if not (Path(path) / file).is_file():
            continue
        with np.load(Path(path) / file, allow_pickle=False) as z:
            for key in z.files:
                kind, _, name = key.partition("__")
                (preds if kind == "p" else conditional)[name] = z[key]
    return preds, conditional


def run_source(
    source: str, n_boot: int = 300, seed: int = 0, root: Path | None = None, threads: int = 4
) -> dict[str, Any]:
    """Fit the LightGBM baseline if it has not been fitted, evaluate everything, save results.json."""
    path = Path(root) if root is not None else data_dir(source)
    data = FunnelData.load(path)
    training = {}
    if (path / "training.json").is_file():
        training = json.loads((path / "training.json").read_text(encoding="utf-8"))
    if not (path / "predictions_lightgbm.npz").is_file():
        out, report = fit_lightgbm(data, threads=threads, seed=seed)
        np.savez_compressed(path / "predictions_lightgbm.npz", p__lightgbm=out)
        write_json(path / "lightgbm.json", report)
    if (path / "lightgbm.json").is_file():
        training["lightgbm"] = json.loads((path / "lightgbm.json").read_text(encoding="utf-8"))
    preds, conditional = load_predictions(path)
    seeds = None
    if (path / "seeds.json").is_file():
        seeds = json.loads((path / "seeds.json").read_text(encoding="utf-8"))
    result = evaluate_source(data, preds, conditional, training, n_boot=n_boot, seed=seed, seeds=seeds)
    write_json(path / "results.json", result)
    return result


def run_source_isolated(source: str, n_boot: int = 300, seed: int = 0, threads: int = 4) -> dict[str, Any]:
    """`run_source` in a fresh Python process, for callers that have PyTorch loaded.

    LightGBM and PyTorch each load their own OpenMP runtime. In one Windows process that has ended in
    access violations on the development machine, so a process that trained the networks does not fit
    the trees itself.
    """
    import os
    import subprocess
    import sys

    import reco

    env = dict(os.environ)
    package_parent = str(Path(reco.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join([package_parent, env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    command = [sys.executable, "-m", "reco.rank.multitask_report", source]
    command += ["--boot", str(n_boot), "--seed", str(seed), "--threads", str(threads)]
    subprocess.run(command, check=True, env=env)
    return json.loads((data_dir(source) / "results.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------
# the Lab document
# --------------------------------------------------------------------------------------


def _table(
    columns: list[tuple[str, str, str]], rows: list[dict[str, Any]], title: str = "", caption: str = ""
):
    block: dict[str, Any] = {
        "type": "table",
        "columns": [
            {"key": k, "label": label, "format": fmt, "align": "left" if fmt == "text" else "right"}
            for k, label, fmt in columns
        ],
        "rows": rows,
    }
    if title:
        block["title"] = title
    if caption:
        block["caption"] = caption
    return block


def _note(text: str, tone: str = "info") -> dict[str, Any]:
    return {"type": "note", "tone": tone, "text": text}


def _kv(rows: list[tuple[str, Any]], title: str = "") -> dict[str, Any]:
    block: dict[str, Any] = {"type": "kv", "rows": [[a, b] for a, b in rows]}
    if title:
        block["title"] = title
    return block


def _clean(x: Any) -> Any:
    """JSON-safe: NumPy scalars to Python, NaN and infinity to None."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def _source_title(r: dict[str, Any]) -> str:
    if r["simulated"]:
        return "Store catalog, simulated logs" if r["source"] == "sim" else f"{r['source']} (synthetic)"
    return f"Benchmark: {r['source']} (real events)"


def _stage_label(r: dict[str, Any], k: int) -> str:
    """The event a stage's probability refers to, e.g. "click and cart per impression"."""
    unit = "impression" if r["simulated"] else "product view"
    return f"{' and '.join(r['tasks'][: k + 1])} per {unit}"


def _stage_rows(stage: dict[str, Any], has_truth: bool) -> list[dict[str, Any]]:
    rows = []
    for name in ORDER:
        m = stage["models"].get(name)
        if m is None:
            continue
        row = {
            "model": LABELS[name],
            "auc": m["auc"],
            "rel_log_loss": m.get("rel_log_loss"),
            "rel_ece": m["rel_ece"],
            "ratio": m["ratio"]["value"],
            "vs": "reference" if name == REFERENCE else m.get("vs_multitask", ""),
            "log_loss": f"{m['log_loss']['value']:.5f}",
        }
        if has_truth:
            row["explained"] = m.get("explained")
        rows.append(row)
    return rows


def _headline(r: dict[str, Any]) -> str:
    """One sentence per source on the last stage, read off the paired intervals."""
    task = r["tasks"][-1]
    models = r["stages"][task]["models"]
    if REFERENCE not in models:
        return ""
    mt = models[REFERENCE]
    better = [LABELS[n] for n, m in models.items() if m.get("vs_multitask") == "better" and n != ORACLE]
    worse = [LABELS[n] for n, m in models.items() if m.get("vs_multitask") == "worse" and n != FLOOR]
    tied = [
        LABELS[n]
        for n, m in models.items()
        if m.get("vs_multitask") == "not separated" and n not in (FLOOR, ORACLE)
    ]
    where = "On simulated store logs" if r["simulated"] else f"On {r['source']}"
    text = (
        f"{where}, the multi-task model's {task} probability over all {r['test_rows']:,} test rows has "
        f"AUC {mt['auc']['value']:.3f} and {mt['rel_log_loss']['value']:.3f} of the base-rate log loss."
    )
    if better:
        text += f" It is beaten on log loss by: {', '.join(better)}."
    if worse:
        text += f" It beats: {', '.join(worse)}."
    if tied:
        text += f" Not separated from it: {', '.join(tied)}."
    return text


def _reliability_block(r: dict[str, Any], task: str) -> list[dict[str, Any]]:
    rel = r["stages"][task]["reliability"]
    series = []
    top = 0.0
    for name, bins in rel.items():
        if not bins:
            continue
        pts = sorted(bins, key=lambda b: b["predicted"])
        top = max(top, max(b["predicted"] for b in pts), max(b["observed"] for b in pts))
        series.append(
            {
                "name": LABELS[name],
                "points": [[b["predicted"], b["observed"]] for b in pts],
                "band": [[b["predicted"], b["observed_low"], b["observed_high"]] for b in pts],
            }
        )
    if not series:
        return []
    series.append({"name": "Perfect calibration", "points": [[0.0, 0.0], [top, top]]})
    blocks = [
        {
            "type": "line",
            "title": f"Reliability of the {task} probability (test period, ten equal-size bins)",
            "x_label": "Mean predicted probability in the bin",
            "y_label": "Observed rate in the bin",
            "series": series,
            "log_x": False,
        }
    ]
    if REFERENCE in rel:
        blocks.append(
            _table(
                [
                    ("bin", "Bin", "integer"),
                    ("n", "Rows", "integer"),
                    ("predicted", "Mean predicted", "text"),
                    ("observed", "Observed rate", "text"),
                    ("interval", "95% interval of the observed rate", "text"),
                ],
                [
                    {
                        "bin": b["bin"],
                        "n": b["n"],
                        "predicted": f"{b['predicted']:.5f}",
                        "observed": f"{b['observed']:.5f}",
                        "interval": f"{b['observed_low']:.5f} to {b['observed_high']:.5f}",
                    }
                    for b in rel[REFERENCE]
                ],
                title=f"Multi-task model, {task}: reliability table",
                caption="Bins hold equal numbers of test rows, ordered by predicted probability. The interval "
                "is a Wilson interval and treats rows as independent.",
            )
        )
    return blocks


def _contrast_block(r: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    has_truth = r["simulated"] and any("true_mean_all" in c for c in r["conditional_contrast"])
    for c in r["conditional_contrast"]:
        what = f"P({c['stage']} | {c['given']})"
        if has_truth:
            rows.append(
                {
                    "what": what,
                    "model": "Simulator's truth",
                    "reached": c.get("true_mean_reached"),
                    "everywhere": c.get("true_mean_all"),
                    "rmse_reached": None,
                    "rmse_all": None,
                    "n": c["rows_reached"],
                }
            )
        else:
            rows.append(
                {
                    "what": what,
                    "model": "Observed rate",
                    "reached": c["observed_given_reached"],
                    "everywhere": None,
                    "n": c["rows_reached"],
                }
            )
        for name, m in c["models"].items():
            rows.append(
                {
                    "what": what,
                    "model": "Multi-task tower" if name == REFERENCE else "Conditional model",
                    "reached": m["mean_reached"],
                    "everywhere": m["mean_all"],
                    "rmse_reached": m.get("rmse_reached"),
                    "rmse_all": m.get("rmse_all"),
                    "n": c["rows_reached"],
                }
            )
    if not rows:
        return []
    columns = [
        ("what", "Quantity", "text"),
        ("model", "Source", "text"),
        ("n", "Test rows that reached the earlier stage", "integer"),
        ("reached", "Mean over those rows", "number"),
        ("everywhere", "Mean over all test rows", "number"),
    ]
    if has_truth:
        columns += [
            ("rmse_reached", "RMSE to truth, those rows", "number"),
            ("rmse_all", "RMSE to truth, all rows", "number"),
        ]
    return [
        _table(
            columns, rows, title="Conditional probabilities inside and outside the rows they were fitted on"
        )
    ]


def _source_sections(r: dict[str, Any]) -> list[dict[str, Any]]:
    sid = "sim" if r["source"] == "sim" else r["source"]
    title = _source_title(r)
    has_truth = r["simulated"] and any(
        "explained" in m for m in r["stages"][r["tasks"][0]]["models"].values()
    )
    rows = r["rows"]
    tr = r["training"] or {}
    device = tr.get("device") or "n/a"
    data_rows = [
        ("A row is", r["entry"]),
        ("Stages", " -> ".join(r["tasks"])),
        (
            "Rows (train / validation / test)",
            f"{rows['train']['rows']:,} / {rows['validation']['rows']:,} / {rows['test']['rows']:,}",
        ),
    ]
    data_rows += [
        (
            f"Rows that reached {task} (train / validation / test)",
            f"{rows['train'][task]:,} / {rows['validation'][task]:,} / {rows['test'][task]:,}",
        )
        for task in r["tasks"]
    ]
    periods = r["meta"].get("periods")
    if periods:
        data_rows.append(
            ("Periods", "; ".join(f"{k} {v['first']} to {v['last']}" for k, v in periods.items()))
        )
    if r["meta"].get("split_rule"):
        data_rows.append(("Split", r["meta"]["split_rule"]))
    data_rows += [
        ("Features", f"{len(r['features']['categorical'])} categorical, {len(r['features']['dense'])} dense"),
        (
            "Neural models trained on",
            f"{device} (PyTorch {tr.get('torch', 'n/a')}), {tr.get('fit_seconds', tr.get('seconds', 'n/a'))} s "
            "for all fits",
        ),
        ("Bootstrap", f"{r['n_boot']} resamples of {r['test_clusters']:,} test clusters"),
    ]
    blocks: list[dict[str, Any]] = []
    if r["simulated"]:
        blocks.append(
            _note(
                "SIMULATED DATA. Every click, cart and purchase in this section was drawn from the simulator's "
                "behaviour model. The numbers say how well the models recover that model from its logs. They "
                "say nothing about real shoppers.",
                "warning",
            )
        )
    else:
        blocks.append(
            _note(
                "REES46 records product views, cart additions and purchases, and no impressions. The click "
                "stage cannot be trained on it: the funnel here starts at a product view.",
                "info",
            )
        )
    blocks.append(_kv(data_rows, "Data and run"))
    sections = [
        {
            "id": f"{sid}_data",
            "title": f"{title}: what was trained on what",
            "text": _headline(r),
            "blocks": blocks,
        }
    ]

    tables = []
    columns = [
        ("model", "Model", "text"),
        ("auc", "AUC", "ci"),
        ("rel_log_loss", "Log loss / base-rate log loss", "ci"),
        ("rel_ece", "Calibration error / base rate", "ci"),
        ("ratio", "Mean prediction / observed rate", "number"),
        ("vs", "Log loss against the multi-task model", "text"),
        ("log_loss", "Log loss", "text"),
    ]
    if has_truth:
        columns.insert(4, ("explained", "Variance of the true probability explained", "ci"))
    for k, task in enumerate(r["tasks"]):
        stage = r["stages"][task]
        tables.append(
            _table(
                columns,
                _stage_rows(stage, has_truth),
                title=f"{task.capitalize()}: {_stage_label(r, k)}",
                caption=f"{stage['positives']:,} positives in {r['test_rows']:,} test rows "
                f"(rate {stage['rate']:.4%}).",
            )
        )
    text = (
        "Every stage is scored over all test rows, not only over the rows that reached the earlier stage. "
        "Intervals are 95% percentile intervals from a cluster bootstrap (rows of one "
        + ("request" if r["simulated"] else "user")
        + ' are resampled together). "Better", "worse" and "not separated" compare log loss with the '
        "multi-task model on the same resamples. Log loss is shown relative to a constant prediction of the "
        "training base rate (1.0 means no better than that); calibration error is the expected calibration "
        "error over ten equal-size bins divided by the base rate. The conventional chain's first stage is the "
        "one-MLP-per-stage model, so the two rows agree there."
    )
    if has_truth:
        text += (
            "\n\nThe simulator knows the probability that generated each label. The column on the variance "
            "of the true probability says how much of it a model accounts for (1 is perfect, 0 is a constant). "
            "The ceiling row scores the true probability itself against the drawn labels, which is the best "
            "any model could do."
        )
    sections.append(
        {"id": f"{sid}_metrics", "title": f"{title}: metrics per stage", "text": text, "blocks": tables}
    )
    study = (r.get("seed_study") or {}).get("rows") or []
    if study:
        rows_ = [
            {
                "model": LABELS[row["model"]],
                "stage": row["stage"],
                "runs": row["runs"],
                "mean": float(np.mean(row["rel_log_loss"])),
                "low": float(np.min(row["rel_log_loss"])),
                "high": float(np.max(row["rel_log_loss"])),
                "auc": float(np.mean(row["auc"])),
                "auc_range": f"{np.min(row['auc']):.4f} to {np.max(row['auc']):.4f}",
            }
            for row in study
        ]
        sections.append(
            {
                "id": f"{sid}_seeds",
                "title": f"{title}: run-to-run variation",
                "text": "The three chained variants were trained again with other random seeds (initial weights "
                "and batch order), with the same protocol and settings. A difference between two variants that "
                "is smaller than the spread between seeds of one variant is not a finding. The bootstrap "
                "intervals above do not include this source of variation.",
                "blocks": [
                    _table(
                        [
                            ("model", "Model", "text"),
                            ("stage", "Stage", "text"),
                            ("runs", "Runs", "integer"),
                            ("mean", "Log loss / base-rate log loss, mean", "number"),
                            ("low", "Lowest run", "number"),
                            ("high", "Highest run", "number"),
                            ("auc", "AUC, mean", "number"),
                            ("auc_range", "AUC, range", "text"),
                        ],
                        rows_,
                    )
                ],
            }
        )
    rel = _reliability_block(r, r["tasks"][-1])
    if rel:
        sections.append(
            {
                "id": f"{sid}_reliability",
                "title": f"{title}: is the {r['tasks'][-1]} probability calibrated?",
                "text": "Test rows are sorted by predicted probability and cut into ten bins of equal size. A "
                "calibrated model lies on the diagonal. The band is the 95% interval of the observed rate.",
                "blocks": rel,
            }
        )
    contrast = _contrast_block(r)
    if contrast:
        text = (
            "A conventional conditional model is fitted only on the rows that reached the earlier stage and "
            "is then applied to every row. The multi-task tower is fitted through the product, on every row. "
            "The table shows what each says inside and outside the rows where the condition holds."
        )
        if r["simulated"]:
            text += (
                " The simulator's true conditional probability is known for every row, so the error of both "
                "can be measured outside the selected rows as well."
            )
        else:
            text += (
                " Outside those rows nothing is observed in real data, so only the left number can be checked "
                "against an observed rate."
            )
        sections.append(
            {
                "id": f"{sid}_selection",
                "title": f"{title}: sample selection",
                "text": text,
                "blocks": contrast,
            }
        )
    return sections


def lab_doc(results: list[dict[str, Any]]) -> dict[str, Any]:
    """The Lab document from the saved results of the sources that have been run."""
    if not results:
        raise ValueError("no results to report: run `reco rank multitask train` first")
    results = sorted(results, key=lambda r: r["simulated"])  # real data first
    any_sim = any(r["simulated"] for r in results)
    badges = []
    if any_sim:
        badges.append({"label": SIMULATED_LABEL, "tone": "warning"})
    if any(not r["simulated"] for r in results):
        badges.append({"label": "Benchmark: real events", "tone": "info"})
    devices = sorted({(r["training"] or {}).get("device") or "n/a" for r in results})
    badges.append({"label": f"trained on {' and '.join(devices)}", "tone": "neutral"})
    sections: list[dict[str, Any]] = [
        {
            "id": "model",
            "title": "The model",
            "text": (
                "One network estimates every stage of the purchase funnel. Categorical features are embedded "
                "and joined with the standardised dense features; DCN-V2 cross layers build explicit feature "
                "interactions; a small set of expert networks is shared by all stages, and each stage mixes "
                "the experts with its own softmax gate (MMoE); each stage has a tower that estimates the "
                "probability of that stage given the one before. The probability of a stage for a row is the "
                "product of the towers up to it, and the loss is a cross-entropy on every product over all "
                "rows (ESMM), so no tower is fitted on a selected subset.\n\n"
                "Baselines are trained on the same rows with the same protocol: early stopping on the "
                "validation period, a refit on train plus validation, one pass over the test period."
            ),
            "blocks": [
                _kv(
                    [
                        (
                            "Cross layer",
                            "x[l+1] = x[0] * (W[l] x[l] + b[l]) + x[l], element-wise product. DCN-V2, Wang et al., "
                            "WWW 2021, arXiv 2008.13535, Eq. 1 (read in the paper). Stacked structure.",
                        ),
                        (
                            "Shared bottom",
                            "f_k(h) = sum_i g_k(h)[i] f_i(h), g_k(h) = softmax(W_gk h). MMoE, Ma et al., KDD 2018. "
                            "The KDD paper could not be fetched, so the form is unverified against the primary "
                            "source; it was read in Zhao et al., RecSys 2019, Eq. 1 and Eq. 2, which restates it.",
                        ),
                        (
                            "Chain and loss",
                            "pCTCVR = pCTR * pCVR; L = sum l(y, pCTR) + sum l(y & z, pCTR * pCVR), both sums over "
                            "all impressions. ESMM, Ma et al., SIGIR 2018, arXiv 1804.07931, Eq. 1 and Eq. 3 "
                            "(read in the paper). The third stage repeats the construction; that extension is "
                            "this project's.",
                        ),
                        (
                            "Served as",
                            "ONNX (features in, stage probabilities out), scored with ONNX Runtime and NumPy. "
                            "The exported graph is checked against PyTorch to 1e-5.",
                        ),
                    ],
                    "Formulas and sources",
                )
            ],
        }
    ]
    for r in results:
        sections += _source_sections(r)
    limits = [
        "The intervals cover the sampling of the test rows, not the run-to-run variation of training. Where a "
        "run-to-run table is shown, read differences between variants against it; the other baselines were "
        "trained with one seed.",
        "Network settings are fixed defaults, not tuned; LightGBM uses fixed defaults too. A tuned baseline "
        "could close or widen any gap shown here.",
        "The benchmark has no impressions, so its funnel starts at a product view and its first stage is the "
        "cart. Its items are anonymous and the model trained on it is never served in the store.",
    ]
    if any_sim:
        limits += [
            "The store model is trained on simulated logs. Its features are popularity, price, category and "
            "rating plus the history; the simulator's click model also depends on a latent taste vector that no "
            "feature here exposes, which caps the click stage well below the ceiling row.",
            "The simulated logs are stationary and split by request order, so the temporal split tests no drift.",
            "The slot position is a feature. At serving time candidates are scored at one fixed slot; the "
            "position effect the model learned is the simulator's examination curve, an assumption.",
        ]
    for r in results:
        ratios = [
            (task, r["stages"][task]["models"].get(REFERENCE, {}).get("ratio", {}).get("value"))
            for task in r["tasks"]
        ]
        if all(v is not None for _, v in ratios) and any(abs(v - 1.0) > 0.1 for _, v in ratios):
            limits.append(
                f"{_source_title(r)}: the served multi-task model is miscalibrated on the test period. Its mean "
                "prediction divided by the observed rate is "
                + ", ".join(f"{v:.2f} for {task}" for task, v in ratios)
                + ". The refit on train plus validation repeats the number of epochs that early stopping chose, "
                "not the weights it chose, and at this learning rate the level of the predictions still moves "
                "from one epoch to the next. A shift of level does not change a ranking, so the AUC stands; a probability read off this model "
                "should be recalibrated first. docs/multitask-ranker.md has the check behind this."
            )
    for r in results:
        if (r["training"] or {}).get("device") != "cpu":
            continue
        n = r["rows"]["train"]["rows"]
        if r["simulated"]:
            limits.append(
                f"{_source_title(r)}: trained on a CPU on {n:,} training rows from "
                f"{r['meta'].get('requests', 0):,} simulated requests, a small sample chosen for a machine whose "
                "GPU was busy. More requests would narrow the intervals of the cart and purchase stages, which "
                "rest on few positives."
            )
        else:
            limits.append(
                f"{_source_title(r)}: trained on a CPU on {n:,} training rows. This is the small "
                "electronics-store dataset; the multi-category month is not on this machine. "
                "notebooks/07_multitask_ranker.ipynb runs the same code on the month in Colab."
            )
    sections.append(
        {
            "id": "limits",
            "title": "Limits",
            "text": "What these numbers do not show.",
            "blocks": [_note(text, "warning" if "imulated" in text else "info") for text in limits],
        }
    )
    summary = " ".join(h for h in (_headline(r) for r in results) if h)
    summary += (
        " Each verdict compares one training run per model on resampled test rows; the run-to-run tables "
        "show how much a rerun with another seed moves the same numbers."
    )
    if any_sim:
        summary = "Part of this page is SIMULATED. " + summary
    return _clean(
        {
            "kind": LAB_KIND,
            "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "data": {
                "title": "Multi-task ranker: click, cart and purchase",
                "summary": summary,
                "badges": badges,
                "sections": sections,
            },
        }
    )


def write_lab_doc(sources: tuple[str, ...] | None = None, out_dir: Path | None = None) -> Path:
    """Collect results.json of the given sources (default: every source that has one) and write the
    Lab document to artifacts/lab/multitask.json."""
    root = data_dir("x").parent
    names = sources or tuple(sorted(p.parent.name for p in root.glob("*/results.json")))
    results = []
    for name in names:
        path = root / name / "results.json"
        if path.is_file():
            results.append(json.loads(path.read_text(encoding="utf-8")))
    doc = lab_doc(results)
    out_dir = Path(out_dir) if out_dir is not None else config.ARTIFACTS / "lab"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{LAB_KIND}.json"
    path.write_text(json.dumps(doc, indent=1, allow_nan=False), encoding="utf-8", newline="\n")
    return path


def main(argv: list[str] | None = None) -> None:
    """`python -m reco.rank.multitask_report SOURCE [SOURCE ...]`: evaluate, then rewrite the Lab document."""
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("sources", nargs="+")
    parser.add_argument("--boot", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    for source in args.sources:
        run_source(source, n_boot=args.boot, seed=args.seed, threads=args.threads)
    print(f"lab document: {write_lab_doc()}")


if __name__ == "__main__":
    main()
