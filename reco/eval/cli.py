"""`reco eval ...` commands."""

from __future__ import annotations

import typer

app = typer.Typer(no_args_is_help=True, help="Tune, evaluate and rank the models.")


def _names(models: str) -> list[str]:
    from reco.eval.zoo import CLASSICAL, ZOO

    if models in ("", "classical"):
        return list(CLASSICAL)
    if models == "all":
        return list(ZOO)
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
