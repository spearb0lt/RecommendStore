"""`reco train ...` commands. Importing this module does not import torch."""

from __future__ import annotations

import typer

app = typer.Typer(no_args_is_help=True, help="Train the PyTorch models and compute content embeddings.")


@app.command()
def run(
    models: str = typer.Option(..., help="Comma-separated names, or 'all'."),
    trials: int = typer.Option(1, help="Tuning trials per model; trial 0 is always the defaults."),
    max_minutes: float = typer.Option(0.0, help="Time limit per tuning fit, in minutes. 0 = none."),
    max_users: int = typer.Option(50_000, help="Users per split for the reported scores. 0 = all."),
    device: str = typer.Option("", help="cuda or cpu. Default: cuda when available."),
    seed: int = 0,
) -> None:
    """Tune on validation, refit on train+validation, score the test period, save the served model."""
    import json

    from reco import config
    from reco.data.store import Dataset
    from reco.eval.cli import leaderboard
    from reco.train import runner

    names = list(runner.NEURAL) if models == "all" else [m.strip() for m in models.split(",") if m.strip()]
    unknown = [n for n in names if n not in runner.NEURAL]
    if unknown:
        raise typer.BadParameter(f"unknown model(s) {unknown}; choose from {sorted(runner.NEURAL)}")
    ds = Dataset.load()
    out_dir = config.ARTIFACTS / "eval" / "training"
    out_dir.mkdir(parents=True, exist_ok=True)
    failed: list[str] = []
    for name in names:
        try:
            summary = runner.train_and_evaluate(
                name,
                ds,
                trials=trials,
                max_minutes=max_minutes or None,
                eval_users=max_users or None,
                seed=seed,
                device=device or None,
            )
        except Exception as exc:  # one model failing must not cancel the rest of a long queue
            failed.append(name)
            typer.echo(f"FAILED {name}: {type(exc).__name__}: {str(exc)[:500]}")
            continue
        (out_dir / f"{name}.json").write_text(json.dumps(summary, indent=2, default=float))
        leaderboard()
    if failed:
        raise typer.Exit(code=1)


@app.command("refit-train")
def refit_train(
    models: str = typer.Option(..., help="Comma-separated names."),
    max_users: int = typer.Option(50_000, help="Users for the validation score. 0 = all."),
    device: str = typer.Option("", help="cuda or cpu. Default: cuda when available."),
    seed: int = 0,
) -> None:
    """Rebuild only the training-period model of a tuned model from its saved settings (no test read)."""
    from reco.data.store import Dataset
    from reco.train import runner

    names = [m.strip() for m in models.split(",") if m.strip()]
    unknown = [n for n in names if n not in runner.NEURAL]
    if unknown:
        raise typer.BadParameter(f"unknown model(s) {unknown}; choose from {sorted(runner.NEURAL)}")
    ds = Dataset.load()
    for name in names:
        out = runner.refit_training_period(
            name, ds, eval_users=max_users or None, seed=seed, device=device or None
        )
        typer.echo(
            f"{name}: {out['epochs']} epochs, validation ndcg@10 {out['val']['ndcg@10']:.4f} "
            f"(tuning: {out['tuning_validation_score']}); saved {runner.MODEL_TRAIN_DIR / name}"
        )


@app.command("refit")
def refit(
    models: str = typer.Option(..., help="Comma-separated names."),
    max_users: int = typer.Option(50_000, help="Users per split for the reported scores. 0 = all."),
    device: str = typer.Option("", help="cuda or cpu. Default: cuda when available."),
    seed: int = 0,
    replace: bool = typer.Option(False, help="Overwrite a test row that is already there."),
) -> None:
    """Fit tuned models again from their saved settings, both copies, without a search (a clean clone's check)."""
    import json

    from reco import config
    from reco.data.store import Dataset
    from reco.eval.cli import leaderboard
    from reco.train import runner

    names = [m.strip() for m in models.split(",") if m.strip()]
    unknown = [n for n in names if n not in runner.NEURAL]
    if unknown:
        raise typer.BadParameter(f"unknown model(s) {unknown}; choose from {sorted(runner.NEURAL)}")
    ds = Dataset.load()
    out_dir = config.ARTIFACTS / "eval" / "training"
    out_dir.mkdir(parents=True, exist_ok=True)
    failed: list[str] = []
    for name in names:
        try:
            summary = runner.refit_from_settings(
                name, ds, eval_users=max_users or None, seed=seed, device=device or None, replace=replace
            )
        except Exception as exc:  # one model failing must not cancel the rest of a long queue
            failed.append(name)
            typer.echo(f"FAILED {name}: {type(exc).__name__}: {str(exc)[:500]}")
            continue
        (out_dir / f"{name}.json").write_text(json.dumps(summary, indent=2, default=float))
        leaderboard()
    if failed:
        raise typer.Exit(code=1)


@app.command("embed-text")
def embed_text(model: str = "", batch_size: int = 256, device: str = "") -> None:
    """Sentence embeddings of the product text, and the content-neighbour model built on them."""
    from reco.data.store import Dataset
    from reco.train import embed

    embed.run_text(Dataset.load(), model or embed.TEXT_MODEL, batch_size, device or None)


@app.command("embed-images")
def embed_images(batch_size: int = 128, workers: int = 16, limit: int = 0, device: str = "") -> None:
    """CLIP embeddings of the main product image (downloads each image once, keeps none)."""
    from reco.data.store import Dataset
    from reco.train import embed

    embed.run_images(Dataset.load(), batch_size, workers, limit or None, device or None)


@app.command("upgrade-semantic")
def upgrade_semantic(label: str = "semantic_ids") -> None:
    """Convert a semantic-ID model saved with one decoder row per beam to the decoder the search uses
    now. The old graph is kept under artifacts/models/_replaced/ and must be reproduced first."""
    from reco.eval import runner
    from reco.train import semantic

    path = runner.MODEL_DIR / label
    diff = semantic.upgrade_decoder(path, backup=runner.MODEL_DIR / "_replaced" / f"{label}.decoder.onnx")
    typer.echo(f"{path}: decoder converted, largest relative difference to the old graph {diff:.2e}")


@app.command("check-gru4rec")
def check_gru4rec(
    repo: str = typer.Option("", help="Directory holding a clone of the official GRU4Rec PyTorch code."),
    paramfiles: str = typer.Option(
        "", help="Comma-separated names from the clone's paramfiles/. Default: two."
    ),
    max_users: int = typer.Option(50_000, help="Users per split, as on the leaderboard. 0 = all."),
    device: str = typer.Option("", help="cuda or cpu. Default: cuda when available."),
    ours_only: bool = typer.Option(
        False,
        help="After this project's GRU4Rec was trained again: keep the official side of the saved "
        "check and take this project's side from its saved test row. Trains nothing.",
    ),
) -> None:
    """Train the official GRU4Rec on the same data and compare it with this project's on the test period."""
    from pathlib import Path

    from reco.data.store import Dataset
    from reco.train import official_gru4rec as check

    if ours_only:
        typer.echo(check.refresh_ours(Dataset.load())["verdict"])
        return
    if not repo:
        raise typer.BadParameter("--repo is needed unless --ours-only is given")
    names = [p.strip() for p in paramfiles.split(",") if p.strip()] or list(check.DEFAULT_PARAMFILES)
    summary = check.run_check(
        Path(repo), Dataset.load(), paramfiles=names, eval_users=max_users or None, device=device or None
    )
    typer.echo(summary["verdict"])
