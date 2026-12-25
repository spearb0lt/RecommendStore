"""`reco rank ...` commands: the learned ranker."""

from __future__ import annotations

import typer

from reco.rank import multitask_cli

app = typer.Typer(no_args_is_help=True, help="Train and evaluate the learned ranker.")
app.add_typer(multitask_cli.app, name="multitask")


@app.command()
def train(
    sources: str = typer.Option(
        "", help="Comma-separated retrievers as name or name:n. Default: all available."
    ),
    max_users: int = typer.Option(
        120_000, help="Validation-period users to build training rows from. 0 = all."
    ),
    trials: int = typer.Option(6, help="Tuning trials; trial 0 is always the defaults."),
    eval_users: int = typer.Option(50_000, help="Users for the reported test score. 0 = all."),
    threads: int = 8,
    seed: int = 0,
    name: str = "ltr",
    text_model: str = typer.Option(
        "text_emb", help="Model whose item vectors feed the text-similarity feature. Empty = none."
    ),
) -> None:
    """Train on validation-period labels with training-period features, then score the test period once."""
    import json

    from reco.data.store import Dataset
    from reco.eval.cli import leaderboard
    from reco.rank import train as T

    picked = None
    if sources:
        default_n = dict(T.DEFAULT_SOURCES)
        picked = []
        for part in (p.strip() for p in sources.split(",") if p.strip()):
            model, _, n = part.partition(":")
            picked.append((model, int(n) if n else default_n.get(model, 100)))
    ds = Dataset.load()
    summary = T.train_and_evaluate(
        ds,
        sources=picked,
        max_users=max_users or None,
        trials=trials,
        eval_users=eval_users or None,
        seed=seed,
        threads=threads,
        name=name,
        text_model=text_model or None,
    )
    leaderboard()
    typer.echo(
        json.dumps({k: summary[k] for k in ("sources", "boost", "candidates")}, indent=2, default=float)
    )
    typer.echo(
        "top features by gain: "
        + ", ".join(f"{r['label']} {r['gain_share']:.1%}" for r in summary["importance"][:8])
    )


@app.command()
def prepare(sources: str = "") -> None:
    """Fit training-period copies of the classical retrievers (the ranker's features need them)."""
    from reco.data.store import Dataset
    from reco.rank import train as T

    names = [s.strip() for s in sources.split(",") if s.strip()] or [n for n, _ in T.DEFAULT_SOURCES]
    fitted = T.prepare_sources(Dataset.load(), names)
    typer.echo(f"fitted {len(fitted)}: {', '.join(fitted) if fitted else 'nothing to do'}")
