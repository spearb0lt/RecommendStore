"""Bring tuned models that were trained on another machine into this checkout, in one checked step.

A tuning run (`reco train run --models M --trials N`) leaves seven things for a model:

    configs/models/M.yaml                 the chosen settings
    artifacts/eval/tuning/M.json          every trial
    artifacts/eval/training/M.json        the run's summary
    artifacts/eval/test/M.json            the test row of the served model
    artifacts/models/M/                   the served model (fitted up to validation)
    artifacts/eval/val/M.json             the validation row of the training-period model
    artifacts/models_train/M/             the training-period model (rankers and validation studies)

Results of a Colab VM come back as unpacked zips shaped like the repository
(`artifacts/colab/<stamp>/configs/...`, `.../artifacts/...`). For every model named, this script

1. takes the source with the newest complete tuning (settings, trials, summary, test row, served
   model), and for the last two pieces the newest source whose training-period model was fitted
   with those same settings: the tuning run's own (its best trial, stopped at the chosen epoch)
   or one made by `reco train refit-train`, which can be in another source;
2. checks that the pieces belong together (same dataset, same settings in every file, the served
   model's recorded test score equal to the test row, enough trials);
3. with `--apply`, copies what is in the checkout now to a backup folder and puts the pieces in.

All or nothing: if one named model is incomplete, nothing is copied, because the learned rankers
are trained on several of these retrievers together. Without `--apply` it only prints the plan.

    uv run --no-sync python scripts/adopt_tuned.py --models sasrec,hstu artifacts/colab/20270102-*
    uv run --no-sync python scripts/adopt_tuned.py --models ... --apply <sources>

Afterwards everything derived from the models has to be built again (rankers, leaderboard, cards,
exports, studies); `PICKUP.md` lists the commands.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]

# piece name -> path relative to a source or to the checkout ("{m}" is the model's name)
RUN_PIECES = {
    "settings": "configs/models/{m}.yaml",
    "trials": "artifacts/eval/tuning/{m}.json",
    "summary": "artifacts/eval/training/{m}.json",
    "test row": "artifacts/eval/test/{m}.json",
    "served model": "artifacts/models/{m}",
}
TRAIN_PIECES = {
    "validation row": "artifacts/eval/val/{m}.json",
    "training-period model": "artifacts/models_train/{m}",
}


@dataclass
class Plan:
    model: str
    run_source: Path | None = None
    train_source: Path | None = None
    tuned_at: str = ""
    trials: int = 0
    validation_score: float | None = None
    test_ndcg10: float | None = None
    problems: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return self.run_source is not None and self.train_source is not None and not self.problems

    def copies(self) -> list[tuple[Path, str]]:
        """(source path, path relative to the checkout) for every piece."""
        assert self.run_source is not None and self.train_source is not None
        out = [
            (self.run_source / rel.format(m=self.model), rel.format(m=self.model))
            for rel in RUN_PIECES.values()
        ]
        out += [
            (self.train_source / rel.format(m=self.model), rel.format(m=self.model))
            for rel in TRAIN_PIECES.values()
        ]
        return out


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _holds(params: dict[str, Any], chosen: dict[str, Any]) -> bool:
    """Every chosen setting is in `params` with the same value (a saved model adds a few of its own)."""
    return all(k in params and params[k] == v for k, v in chosen.items())


def _check_run(
    source: Path, model: str, dataset_version: str, min_trials: int
) -> tuple[dict[str, Any] | None, list[str]]:
    """The tuning of `model` in `source`: its facts if the five pieces are there and agree, else why not."""
    paths = {name: source / rel.format(m=model) for name, rel in RUN_PIECES.items()}
    missing = [name for name, p in paths.items() if not p.exists()]
    if missing:
        return None, [f"missing {', '.join(missing)}"]
    cfg = yaml.safe_load(paths["settings"].read_text(encoding="utf-8"))
    tuning, summary, test = _json(paths["trials"]), _json(paths["summary"]), _json(paths["test row"])
    if not (paths["served model"] / "model.json").is_file():
        return None, ["served model has no model.json"]
    served = _json(paths["served model"] / "model.json")
    chosen = cfg.get("params", {})
    why: list[str] = []
    if cfg.get("dataset_version") != dataset_version:
        why.append(
            f"settings are for dataset {cfg.get('dataset_version')}, this checkout has {dataset_version}"
        )
    if int(cfg.get("trials", 0)) < min_trials or int(tuning.get("budget", 0)) < min_trials:
        why.append(f"{cfg.get('trials')} trial(s) of a budget of {tuning.get('budget')}, {min_trials} asked")
    scores = [t["ndcg@10"] for t in tuning.get("trials", []) if t.get("ndcg@10") is not None]
    if not scores or max(scores) != cfg.get("validation_score"):
        why.append("the settings' validation score is not the best trial's")
    if summary.get("params") != chosen:
        why.append("the summary has other settings")
    if test.get("split") != "test" or not _holds(test.get("params", {}), chosen):
        why.append("the test row has other settings")
    if not _holds(served.get("params", {}), chosen):
        why.append("the served model has other settings")
    meta = served.get("meta", {})
    if meta.get("trained_upto") != "val":
        why.append(f"the served model is fitted up to {meta.get('trained_upto')!r}, not validation")
    if meta.get("test_ndcg10") != test.get("metrics", {}).get("ndcg@10", {}).get("value"):
        why.append("the served model's recorded test score is not the test row's")
    facts = {
        "chosen": chosen,
        "tuned_at": str(tuning.get("tuned_at", "")),
        "trials": int(cfg.get("trials", 0)),
        "validation_score": cfg.get("validation_score"),
        "test_ndcg10": meta.get("test_ndcg10"),
    }
    return (facts if not why else None), why


def _check_train(
    source: Path, model: str, chosen: dict[str, Any], dataset_version: str, validation_score: float | None
) -> tuple[str | None, list[str]]:
    """When `source` holds a training-period model of `model` fitted with `chosen`: its row's timestamp.

    Such a model is made in one of two ways and both are accepted. The tuning run saves its best
    trial: that fit was stopped early, so its settings still carry the search's epoch limit, its
    weights are those of its best epoch, and it recorded the validation score the settings file
    has. `reco train refit-train` fits for exactly the chosen number of epochs without validating.
    """
    paths = {name: source / rel.format(m=model) for name, rel in TRAIN_PIECES.items()}
    missing = [name for name, p in paths.items() if not p.exists()]
    if missing or not (paths["training-period model"] / "model.json").is_file():
        return None, [f"missing {', '.join(missing) or 'model.json'}"]
    saved = _json(paths["training-period model"] / "model.json")
    row = _json(paths["validation row"])
    why: list[str] = []
    epochs = chosen.get("epochs")
    rest = {k: v for k, v in chosen.items() if k != "epochs"}
    params = saved.get("params", {})
    meta = saved.get("meta", {})
    training = meta.get("training") or {}
    if not _holds(params, rest):
        why.append("the training-period model has other settings")
    elif training.get("best_epoch") != epochs:
        why.append(
            f"the training-period model holds the weights of epoch {training.get('best_epoch')}, "
            f"the settings chose {epochs}"
        )
    elif params.get("epochs") != epochs and training.get("best_metric") != validation_score:
        why.append(
            "the training-period model is the best epoch of another run "
            "(its validation score is not the settings')"
        )
    if meta.get("trained_upto") != "train":
        why.append(f"it is fitted up to {meta.get('trained_upto')!r}, not the training period")
    if meta.get("dataset_version") != dataset_version:
        why.append(f"it is for dataset {meta.get('dataset_version')}")
    row_params = row.get("params", {})
    if (
        row.get("split") != "val"
        or not _holds(row_params, rest)
        or row_params.get("epochs") != params.get("epochs")
    ):
        why.append("the validation row has other settings")
    return (str(row.get("evaluated_at", "")) if not why else None), why


def plan_model(model: str, sources: list[Path], dataset_version: str, min_trials: int) -> Plan:
    plan = Plan(model)
    runs: list[tuple[str, Path, dict[str, Any]]] = []
    rejected: list[str] = []
    for source in sources:
        facts, why = _check_run(source, model, dataset_version, min_trials)
        if facts is not None:
            runs.append((facts["tuned_at"], source, facts))
        elif not why[0].startswith("missing"):
            rejected.append(f"{source.name}: {'; '.join(why)}")
    if not runs:
        plan.problems.append(
            "no source holds a complete tuning" + (f" ({' | '.join(rejected)})" if rejected else "")
        )
        return plan
    _, plan.run_source, facts = max(runs, key=lambda r: r[0])
    plan.tuned_at, plan.trials = facts["tuned_at"], facts["trials"]
    plan.validation_score, plan.test_ndcg10 = facts["validation_score"], facts["test_ndcg10"]
    trains: list[tuple[str, Path]] = []
    rejected = []
    for source in sources:
        stamp, why = _check_train(source, model, facts["chosen"], dataset_version, facts["validation_score"])
        if stamp is not None:
            trains.append((stamp, source))
        elif not why[0].startswith("missing"):
            rejected.append(f"{source.name}: {'; '.join(why)}")
    if not trains:
        plan.problems.append(
            "no source holds the training-period model for these settings"
            + (f" ({' | '.join(rejected)})" if rejected else "")
            + "; make it with `reco train refit-train`"
        )
        return plan
    _, plan.train_source = max(trains, key=lambda t: t[0])
    return plan


def apply(plans: list[Plan], dest: Path, backup: Path) -> list[str]:
    """Back up what is in `dest`, then copy every piece in. Returns the relative paths written."""
    todo = [(src, rel) for plan in plans for src, rel in plan.copies()]
    clashes = [rel for _, rel in todo if (backup / rel).exists()]
    if clashes:
        raise FileExistsError(
            f"the backup already holds {clashes[:3]}{' ...' if len(clashes) > 3 else ''}: {backup}"
        )
    for _, rel in todo:  # the whole backup first: a failure while copying in leaves it complete
        here = dest / rel
        if here.exists():
            (backup / rel).parent.mkdir(parents=True, exist_ok=True)
            if here.is_dir():
                shutil.copytree(here, backup / rel)
            else:
                shutil.copy2(here, backup / rel)
    for src, rel in todo:
        here = dest / rel
        here.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            if here.exists():
                shutil.rmtree(here)
            shutil.copytree(src, here)
        else:
            shutil.copy2(src, here)
    return [rel for _, rel in todo]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "sources",
        nargs="+",
        type=Path,
        help="folders shaped like the repository, e.g. artifacts/colab/<stamp>",
    )
    ap.add_argument("--models", required=True, help="comma-separated model names")
    ap.add_argument("--trials", type=int, default=10, help="the budget every model must have been tuned with")
    ap.add_argument("--dest", type=Path, default=ROOT, help="the checkout to write into")
    ap.add_argument(
        "--backup", type=Path, default=None, help="default: <dest>/artifacts/backup/before-tuning"
    )
    ap.add_argument("--apply", action="store_true", help="copy; without it only the plan is printed")
    args = ap.parse_args(argv)

    dest: Path = args.dest
    backup: Path = args.backup or dest / "artifacts" / "backup" / "before-tuning"
    version = _json(dest / "data" / "processed" / "manifest.json")["dataset_version"]
    sources = [s for s in args.sources if s.is_dir()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    plans = [plan_model(m, sources, version, args.trials) for m in models]
    for plan in plans:
        if plan.complete:
            assert plan.run_source is not None and plan.train_source is not None
            print(
                f"{plan.model:16s} ok    {plan.trials} trials, tuned {plan.tuned_at}, validation "
                f"{plan.validation_score:.4f}, test {plan.test_ndcg10:.4f} | run: {plan.run_source.name} | "
                f"training-period model: {plan.train_source.name}"
            )
        else:
            print(f"{plan.model:16s} NOT READY  {'; '.join(plan.problems)}")
    ready = all(p.complete for p in plans)
    if not args.apply:
        print(
            "plan only (no --apply)." + ("" if ready else " Not every model is ready: --apply would refuse.")
        )
        return 0 if ready else 1
    if not ready:
        print("nothing copied: not every model is ready.")
        return 1
    written = apply(plans, dest, backup)
    print(f"copied {len(written)} pieces for {len(plans)} models into {dest}; what was there is in {backup}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
