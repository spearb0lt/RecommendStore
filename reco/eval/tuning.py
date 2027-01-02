"""The Lab's Tuning page: what each search on the validation period tried, and what it changed.

Every trained model writes a record of its search to `artifacts/eval/tuning/<model>.json`: one
entry per trial with the settings and the validation score, trial 0 being the defaults. This
module reads those records and the saved test rows and answers three questions:

  1. Did every model get the same budget? (trials run against trials allowed)
  2. What was the search worth on validation? (default settings against the best trial)
  3. Did a larger budget change the test score? (the row before against the row now, when the
     rows from before a tuning round were kept: `scripts/adopt_tuned.py` keeps them under
     `artifacts/backup/before-tuning/`)

Nothing is fitted or scored here. The rows from before are copied into the saved result
(`artifacts/eval/tuning_report.json`), so the page can be rebuilt after the backup is gone.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from reco import config
from reco.eval import runner

METRIC = "ndcg@10"
GAIN_NOTED = 0.05  # a best trial this far above the default settings (relative) is named in the summary
BEFORE_DIR = config.ARTIFACTS / "backup" / "before-tuning"
RESULT_NAME = "tuning_report.json"


def _load(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _test_metric(row: dict[str, Any] | None) -> dict[str, Any] | None:
    cell = ((row or {}).get("metrics") or {}).get(METRIC)
    if not isinstance(cell, dict) or cell.get("value") is None:
        return None
    return {"value": float(cell["value"]), "ci_low": cell.get("ci_low"), "ci_high": cell.get("ci_high")}


def _search(record: dict[str, Any]) -> dict[str, Any] | None:
    """One model's search in numbers, or None when the record holds no scored trial."""
    trials = [t for t in record.get("trials", []) if isinstance(t.get(METRIC), int | float)]
    if not trials:
        return None
    best = max(trials, key=lambda t: t[METRIC])
    first = trials[0] if trials[0].get("trial", 0) == 0 else None
    default = None if first is None else float(first[METRIC])
    n = len(trials)
    return {
        "n_trials": n,
        "budget": int(record.get("budget", n)),
        "default": default,
        "low": float(min(t[METRIC] for t in trials)),
        "best": float(best[METRIC]),
        "best_trial": int(best.get("trial", 0)),
        "gain": None if n < 2 or not default else float(best[METRIC]) / default - 1.0,
        "minutes": sum(float(t.get("seconds", 0.0)) for t in trials) / 60.0,
        "eval_users": record.get("eval_users", record.get("val_users")),
        "ranker": "sources" in record,
        "grid": record.get("search") == "grid",
    }


def compare(before: dict[str, Any], now: dict[str, Any]) -> str:
    """How two test rows of one model stand to each other, in words."""
    if None in (before.get("ci_low"), before.get("ci_high"), now.get("ci_low"), now.get("ci_high")):
        return "no interval"
    if now["ci_low"] <= before["ci_high"] and before["ci_low"] <= now["ci_high"]:
        return "intervals overlap"
    return "higher, intervals apart" if now["value"] > before["value"] else "lower, intervals apart"


def collect(eval_dir: Path | None = None, before_dir: Path | None = None) -> dict[str, Any]:
    """Read the search records, the test rows and, when they were kept, the rows from before."""
    eval_dir = eval_dir or runner.EVAL_DIR
    before_dir = before_dir or BEFORE_DIR
    models: dict[str, dict[str, Any]] = {}
    for path in sorted((eval_dir / "tuning").glob("*.json")):
        record = _load(path)
        search = _search(record) if record else None
        if search is None:
            continue
        test = _load(eval_dir / "test" / f"{path.stem}.json")
        models[path.stem] = {
            **search,
            "family": (test or {}).get("family", "ranker" if search["ranker"] else ""),
            "test": _test_metric(test),
            "dataset_version": record.get("dataset_version", ""),
        }

    unrecorded = []
    for path in sorted((eval_dir / "test").glob("*.json")):
        if path.stem in models:
            continue
        test = _load(path) or {}
        cfg_path = config.CONFIGS / "models" / f"{path.stem}.yaml"
        cfg = (yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}) if cfg_path.is_file() else {}
        unrecorded.append(
            {
                "model": path.stem,
                "family": test.get("family", ""),
                "trials": cfg.get("trials"),
                "test": _test_metric(test),
            }
        )

    # The rows from before a tuning round: from the backup while it exists, else from the last result.
    saved = (_load(eval_dir / RESULT_NAME) or {}).get("before", {})
    before: dict[str, dict[str, Any]] = {}
    for name in models:
        old_record = _load(before_dir / "artifacts" / "eval" / "tuning" / f"{name}.json")
        old_test = _test_metric(_load(before_dir / "artifacts" / "eval" / "test" / f"{name}.json"))
        old_search = _search(old_record) if old_record else None
        if old_search is not None and old_test is not None:
            before[name] = {"n_trials": old_search["n_trials"], "test": old_test}
        elif name in saved:
            before[name] = saved[name]
    # a row from before is only a comparison while the model has been searched again since
    before = {
        name: row
        for name, row in before.items()
        if models[name]["test"] is not None
        and (row["n_trials"] != models[name]["n_trials"] or row["test"] != models[name]["test"])
    }
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "metric": METRIC,
        "models": models,
        "unrecorded": unrecorded,
        "before": before,
    }


def _trials_text(row: dict[str, Any]) -> str:
    return f"{row['n_trials']} of {row['budget']}"


def lab_doc(result: dict[str, Any]) -> dict[str, Any]:
    models: dict[str, dict[str, Any]] = result["models"]
    searched = {n: r for n, r in models.items() if not r["ranker"]}
    rankers = {n: r for n, r in models.items() if r["ranker"]}
    before: dict[str, dict[str, Any]] = result["before"]
    order = sorted(searched, key=lambda n: -searched[n]["best"])

    budgets = Counter(r["budget"] for r in searched.values())
    usual = budgets.most_common(1)[0][0] if budgets else 0
    full = [n for n in order if searched[n]["n_trials"] == usual]
    nothing = [n for n in order if searched[n]["n_trials"] == 1 and searched[n]["budget"] > 1]
    fewer = [n for n in order if n not in full and n not in nothing]
    gained = [n for n in order if (searched[n]["gain"] or 0.0) > GAIN_NOTED]

    summary = (
        f"{len(full)} of {len(searched)} models had {usual} trials on the validation period. "
        f"The best trial is more than {GAIN_NOTED:.0%} above the default settings for {len(gained)} of them"
        + (f" ({', '.join(gained)})" if gained else "")
        + "."
    )
    overlap = [
        n for n, row in before.items() if compare(row["test"], models[n]["test"]) == "intervals overlap"
    ]
    if before:
        summary += (
            f" {len(before)} models were searched again with a larger budget; for {len(overlap)} of them "
            "the test interval of the new model overlaps the old one."
        )

    budget_parts = []
    if fewer:
        budget_parts.append(
            "A smaller budget: " + ", ".join(f"{n} ({_trials_text(searched[n])})" for n in fewer) + "."
        )
    if nothing:
        budget_parts.append("Nothing to search (no settings): " + ", ".join(nothing) + ".")
    grids = [n for n in order if searched[n].get("grid")]
    if grids:
        budget_parts.append("A fixed grid over one setting, not random draws: " + ", ".join(grids) + ".")
    unrecorded = result.get("unrecorded") or []
    if unrecorded:
        budget_parts.append(
            "No trial record (a fixed grid or no search; the model card says which): "
            + ", ".join(
                f"{r['model']} ({r['trials']} settings)" if r.get("trials") else r["model"]
                for r in unrecorded
            )
            + "."
        )

    sections: list[dict[str, Any]] = [
        {
            "id": "search",
            "title": "The search on the validation period",
            "text": (
                "Each model is fitted on the training period with a set of settings and scored on the "
                "validation period; that is one trial. Trial 0 is always the default settings, the others are "
                "drawn at random from the model's search space with a fixed seed. The settings with the best "
                "validation NDCG@10 are kept. The test period plays no part in the choice.\n\n"
                "The gain column is the best trial over the default settings. A small gain means the "
                "defaults were already on the plateau, not that the search failed."
            ),
            "blocks": [
                {
                    "type": "bar",
                    "title": "Validation NDCG@10: default settings and best trial",
                    "y_label": "NDCG@10",
                    "categories": [n for n in order if searched[n]["n_trials"] > 1],
                    "series": [
                        {
                            "name": "Default settings",
                            "values": [
                                searched[n]["default"] or 0.0 for n in order if searched[n]["n_trials"] > 1
                            ],
                        },
                        {
                            "name": "Best trial",
                            "values": [searched[n]["best"] for n in order if searched[n]["n_trials"] > 1],
                        },
                    ],
                },
                {
                    "type": "table",
                    "columns": [
                        {"key": "model", "label": "Model", "format": "text"},
                        {"key": "family", "label": "Family", "format": "text"},
                        {"key": "trials", "label": "Trials", "format": "text", "align": "right"},
                        {"key": "default", "label": "Default settings", "format": "number", "align": "right"},
                        {"key": "low", "label": "Lowest trial", "format": "number", "align": "right"},
                        {"key": "best", "label": "Best trial", "format": "number", "align": "right"},
                        {"key": "gain", "label": "Gain over default", "format": "percent", "align": "right"},
                        {"key": "best_trial", "label": "Chosen trial", "format": "integer", "align": "right"},
                        {"key": "minutes", "label": "Search, minutes", "format": "text", "align": "right"},
                    ],
                    "rows": [
                        {
                            "model": n,
                            "family": searched[n]["family"],
                            "trials": _trials_text(searched[n]),
                            "default": searched[n]["default"],
                            "low": searched[n]["low"],
                            "best": searched[n]["best"],
                            "gain": searched[n]["gain"],
                            "best_trial": searched[n]["best_trial"],
                            "minutes": f"{searched[n]['minutes']:.1f}",
                        }
                        for n in order
                    ],
                    "caption": (
                        "NDCG@10 on a fixed sample of validation users, full-catalog ranking. Chosen trial 0 "
                        "means the default settings won. The search time is the sum of the trials; the final "
                        "fits are not in it."
                    ),
                },
                *([{"type": "note", "tone": "info", "text": " ".join(budget_parts)}] if budget_parts else []),
            ],
        }
    ]

    if before:
        rows = [
            {
                "model": n,
                "trials": f"{before[n]['n_trials']} to {models[n]['n_trials']}",
                "before": before[n]["test"],
                "now": models[n]["test"],
                "verdict": compare(before[n]["test"], models[n]["test"]),
            }
            for n in sorted(before, key=lambda n: -models[n]["test"]["value"])
        ]
        sections.append(
            {
                "id": "test",
                "title": "Did a larger budget change the test score?",
                "text": (
                    "These models were searched again with more trials. Each row compares the model that was "
                    "served before with the one chosen by the larger search, both refitted on training plus "
                    "validation and scored once on the same test users. Two rows whose intervals overlap are "
                    "not told apart by this test set."
                ),
                "blocks": [
                    {
                        "type": "table",
                        "columns": [
                            {"key": "model", "label": "Model", "format": "text"},
                            {"key": "trials", "label": "Trials", "format": "text", "align": "right"},
                            {
                                "key": "before",
                                "label": "Test NDCG@10 before",
                                "format": "ci",
                                "align": "right",
                            },
                            {"key": "now", "label": "Test NDCG@10 now", "format": "ci", "align": "right"},
                            {"key": "verdict", "label": "Comparison", "format": "text"},
                        ],
                        "rows": rows,
                        "caption": "95% bootstrap intervals over users.",
                    }
                ],
            }
        )

    if rankers:
        sections.append(
            {
                "id": "rankers",
                "title": "The learned rankers",
                "text": (
                    "A ranker is searched on users held out from its own training lists, so its trial scores "
                    "are NDCG@10 within the candidate lists and are not on the scale of the table above."
                ),
                "blocks": [
                    {
                        "type": "table",
                        "columns": [
                            {"key": "model", "label": "Model", "format": "text"},
                            {"key": "trials", "label": "Trials", "format": "integer", "align": "right"},
                            {
                                "key": "default",
                                "label": "Default settings",
                                "format": "number",
                                "align": "right",
                            },
                            {"key": "best", "label": "Best trial", "format": "number", "align": "right"},
                            {
                                "key": "gain",
                                "label": "Gain over default",
                                "format": "percent",
                                "align": "right",
                            },
                            {
                                "key": "best_trial",
                                "label": "Chosen trial",
                                "format": "integer",
                                "align": "right",
                            },
                        ],
                        "rows": [
                            {
                                "model": n,
                                "trials": r["n_trials"],
                                "default": r["default"],
                                "best": r["best"],
                                "gain": r["gain"],
                                "best_trial": r["best_trial"],
                            }
                            for n, r in sorted(rankers.items())
                        ],
                    }
                ],
            }
        )

    versions = sorted({r["dataset_version"] for r in models.values() if r["dataset_version"]})
    return {
        "kind": "tuning",
        "generated_at": result["generated_at"],
        "data": {
            "title": "Tuning",
            "summary": summary,
            "badges": [{"label": f"dataset {v}", "tone": "neutral"} for v in versions],
            "sections": sections,
        },
    }


def write(before_dir: Path | None = None) -> Path:
    """Collect, save the result next to the other evaluation files and write the Lab document."""
    result = collect(before_dir=before_dir)
    runner.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (runner.EVAL_DIR / RESULT_NAME).write_text(json.dumps(result, indent=2, default=float))
    runner.LAB_DIR.mkdir(parents=True, exist_ok=True)
    path = runner.LAB_DIR / "tuning.json"
    path.write_text(json.dumps(lab_doc(result), indent=2, default=float))
    return path
