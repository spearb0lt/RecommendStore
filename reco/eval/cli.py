"""`reco eval ...` commands."""

from __future__ import annotations

import typer

app = typer.Typer(no_args_is_help=True, help="Tune, evaluate and rank the models.")


def _names(models: str) -> list[str]:
    from reco.eval.zoo import CLASSICAL, ZOO

    if models in ("", "classical"):
        return list(CLASSICAL)
    if models == "all":
        # the complement model is tuned on baskets by `reco eval complements`, not on next-item accuracy
        return [n for n in ZOO if n != "complement"]
    return [m.strip() for m in models.split(",") if m.strip()]


@app.command()
def tune(models: str = "classical", trials: int = 10, max_users: int = 15000, seed: int = 0) -> None:
    """Random-search each model on the validation period (same budget for all)."""
    from reco.data.store import Dataset
    from reco.eval import runner

    ds = Dataset.load()
    for name in _names(models):
        runner.tune(name, ds, n_trials=trials, max_users=max_users, seed=seed)


@app.command()
def run(models: str = "classical", no_val: bool = False, max_users: int = 50_000) -> None:
    """Fit with tuned parameters, report validation and test, save the evaluated artifact.

    Scores are computed on a fixed-seed sample of `max_users` users per split (the same users for
    every model). Pass --max-users 0 to use every user; it takes several minutes per model.
    """
    from reco.data.store import Dataset
    from reco.eval import runner

    ds = Dataset.load()
    for name in _names(models):
        runner.run_final(name, ds, also_val=not no_val, max_users=max_users or None)
    leaderboard()


@app.command()
def leaderboard() -> None:
    """Rebuild the leaderboard documents from the saved results."""
    import json
    from datetime import UTC, datetime

    from reco import config
    from reco.eval import runner

    split = json.loads((config.PROCESSED / "split.json").read_text())
    manifest = json.loads((config.PROCESSED / "manifest.json").read_text())

    def day(ms: int) -> str:
        return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%d")

    note = (
        f"Global temporal split. Train: before {day(split['t_val_ms'])}. Validation: {day(split['t_val_ms'])} to "
        f"{day(split['t_test_ms'])}. Test: from {day(split['t_test_ms'])}. Full-catalog ranking, seen items excluded, "
        "no sampled negatives. Validation rows are fitted on train; test rows are fitted on train plus validation. "
        "Every row states how many users it was scored on; all models share one fixed-seed sample of users."
    )
    paths = runner.build_leaderboard(manifest["dataset_version"], note)
    for split_name, path in paths.items():
        typer.echo(f"{split_name}: {path}")
    from reco.eval import cards as model_cards

    typer.echo(f"model cards: {model_cards.write(manifest['dataset_version'])}")


@app.command("sync-tracking")
def sync_tracking() -> None:
    """Mirror saved results into MLflow for models that have no run there yet."""
    from reco.eval import tracking
    from reco.eval.runner import EVAL_DIR

    done = tracking.sync_from_results(EVAL_DIR, _dataset_version())
    typer.echo(f"recorded {len(done)} run(s): {', '.join(done) if done else 'nothing to do'}")


def _dataset_version() -> str:
    import json

    from reco import config

    path = config.PROCESSED / "manifest.json"
    return json.loads(path.read_text())["dataset_version"] if path.exists() else ""


@app.command()
def cards() -> None:
    """Write the model cards document for the Lab from the saved runs."""
    from reco.eval import cards as model_cards

    typer.echo(str(model_cards.write(_dataset_version())))


@app.command("tuning-report")
def tuning_report(before: str = "") -> None:
    """Write the Lab's Tuning page from the saved search records (nothing is fitted or scored).

    --before names a folder that holds the rows from before a tuning round, laid out like the
    checkout (`artifacts/eval/test`, `artifacts/eval/tuning`); the default is the backup that
    `scripts/adopt_tuned.py` keeps, `artifacts/backup/before-tuning`.
    """
    from pathlib import Path

    from reco.eval import tuning

    typer.echo(str(tuning.write(Path(before) if before else None)))


@app.command("export-markdown")
def export_markdown(kind: str, out: str = "", sections: str = "") -> None:
    """Write a Lab document (artifacts/lab/<kind>.json) as Markdown, to a file or to the terminal."""
    import json
    from pathlib import Path

    from reco.eval import markdown, runner

    path = runner.LAB_DIR / f"{kind}.json"
    if not path.exists():
        typer.echo(f"no such Lab document: {path}", err=True)
        raise typer.Exit(1)
    keep = [s.strip() for s in sections.split(",") if s.strip()] or None
    command = f"reco eval export-markdown {kind}" + (f" --sections {sections}" if keep else "")
    text = markdown.to_markdown(json.loads(path.read_text(encoding="utf-8")), source=command, sections=keep)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text, encoding="utf-8", newline="\n")
        typer.echo(f"{out}: {len(text.splitlines())} lines")
    else:
        typer.echo(text)


@app.command("cold-start")
def cold_start(models: str = "", max_users: int = 20_000, seed: int = 0, resume: bool = False) -> None:
    """New users after 0 to 5 events, and recall among new items, for every served model.

    Models trained on simulated logs and precomputed neighbour tables are left out and listed on the
    page. Results are saved after each model; --resume continues a run that stopped, and with --models
    it adds the named models to the saved file (without --resume, --models replaces the file)."""
    from reco.data.store import Dataset
    from reco.eval import coldstart

    names = [m.strip() for m in models.split(",") if m.strip()] or None
    result = coldstart.run(Dataset.load(), names=names, max_users=max_users or None, seed=seed, resume=resume)
    typer.echo(str(coldstart.write(result)))


@app.command("export-crosscheck")
def export_crosscheck(model: str = "itemknn", max_users: int = 10_000, seed: int = 0) -> None:
    """Write one model's test-period lists, the relevant items and this project's metric values.

    `uv run scripts/rectools_crosscheck.py` then scores the same lists with RecTools and compares."""
    from reco.data.store import TEST, Dataset
    from reco.eval import crosscheck
    from reco.eval.evaluator import EvalConfig
    from reco.eval.runner import MODEL_DIR
    from reco.models import load_model

    summary = crosscheck.export(
        load_model(MODEL_DIR / model),
        Dataset.load(),
        EvalConfig(split=TEST, max_users=max_users or None, seed=seed, n_boot=0),
    )
    typer.echo(
        f"{crosscheck.OUT_DIR}: {summary['model']}, {summary['n_users']:,} users, "
        f"{summary['relevant_pairs']:,} relevant pairs, ndcg@10 {summary['ours']['ndcg@10']:.6f}"
    )


@app.command("complements")
def complements_cmd(trials: int = 8, max_tasks: int = 20_000, seed: int = 0) -> None:
    """Tune and save the complement model on basket completion; score every model and the bundle rule."""
    from reco.data.store import Dataset
    from reco.eval import complements

    result = complements.run(Dataset.load(), trials=trials, max_tasks=max_tasks or None, seed=seed)
    raw, doc = complements.write(result)
    typer.echo(f"{raw}\n{doc}")
    if result["missing"]["test"]:
        typer.echo("not measured (no fitted model): " + ", ".join(result["missing"]["test"]))


@app.command("seq-shuffle")
def seq_shuffle(
    models: str = typer.Option("", help="comma-separated model names; empty for the study's own list"),
    max_users: int = typer.Option(10_000, help="validation users scored; 0 for all"),
    shuffles: int = typer.Option(5, help="shuffles averaged for the shuffled arm"),
    window: int = typer.Option(50, help="how many of the most recent items are shuffled"),
    seed: int = 0,
) -> None:
    """Do the trained models use the order of a history? Shuffle the input, score the validation period.

    A run that was stopped continues with the model it was in when started again with the same
    options; `--models X` alone writes a result with that model only.
    """
    from reco.data.store import Dataset
    from reco.eval import runner, seqshuffle

    names = tuple(m.strip() for m in models.split(",") if m.strip()) or seqshuffle.MODELS
    result = seqshuffle.run(
        Dataset.load(),
        models=names,
        max_users=max_users or None,
        window=window,
        n_shuffles=shuffles,
        seed=seed,
        log=runner._log,
        progress=seqshuffle.PROGRESS,
    )
    typer.echo(str(seqshuffle.write(result)))
    seqshuffle.PROGRESS.unlink(missing_ok=True)  # everything in it is in the result now
    for name, why in result["skipped"].items():
        typer.echo(f"not measured: {name} ({why})")


@app.command()
def similar(
    max_pairs: int = typer.Option(20_000, help="pairs scored (one a shopper); 0 for all"),
    pages: int = typer.Option(4_000, help="catalog pages checked for a full rail (the product page only)"),
    seed: int = 0,
    surface: str = typer.Option(
        "pdp_similar", help="The rail: pdp_similar, wishlist_cheaper or home_because_viewed."
    ),
) -> None:
    """A rail of similar products through the serving engine: is it filled, and is the next pick in it."""
    from reco.data.store import Dataset
    from reco.eval import policy_eval, runner
    from reco.eval import similar as study

    if surface not in study.TASKS:
        raise typer.BadParameter(f"no task is defined for {surface}; choose from {', '.join(study.TASKS)}")
    result = study.run(
        Dataset.load(),
        policy_eval.load_engine(),
        max_pairs=max_pairs or None,
        n_pages=pages,
        seed=seed,
        log=runner._log,
        surface=surface,
    )
    typer.echo(str(study.write(result)))
    for name, why in result["skipped"].items():
        typer.echo(f"not measured: {name} ({why})")
    if (page := study.write_lab()) is not None:
        typer.echo(str(page))


@app.command()
def ablation(
    max_users: int = 10_000,
    seed: int = 0,
    rows: str = typer.Option(
        "",
        help="Comma-separated row labels to measure again; the other rows are kept from the saved "
        "study (same dataset, users and seed). Empty: every row.",
    ),
) -> None:
    """Score a sequence of policies through the serving engine: what each pipeline stage adds."""
    from reco.data.store import Dataset
    from reco.eval import policy_eval

    only = [r.strip() for r in rows.split(",") if r.strip()] or None
    result = policy_eval.run_ablation(Dataset.load(), max_users=max_users or None, seed=seed, only=only)
    typer.echo(str(policy_eval.write(result)))
    if result["skipped"]:
        typer.echo("not measured (a model is missing): " + ", ".join(result["skipped"]))
