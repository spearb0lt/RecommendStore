"""`reco data ...` commands."""

from __future__ import annotations

import json

import typer

app = typer.Typer(no_args_is_help=True, help="Build the dataset from the official sources.")


@app.command()
def ratings() -> None:
    """Download the official 5-core rating files (about 1 GB)."""
    from reco.data import amazon

    amazon.fetch_ratings()


@app.command()
def candidates(quota: int = 6000, oversample: float = 5.0, tail_frac: float = 0.3, seed: int = 7) -> None:
    """Choose candidate items per department."""
    from reco.data import amazon

    amazon.select_candidates(quota=quota, oversample=oversample, tail_frac=tail_frac, seed=seed)


@app.command()
def meta(dept: str = typer.Option("", help="one department slug; empty for all"), workers: int = 3, force: bool = False) -> None:
    """Stream the metadata files and keep candidates that pass the catalog rules."""
    from reco.data import amazon
    from reco.data.sources import DEPT_BY_SLUG

    if dept:
        amazon.stream_meta(DEPT_BY_SLUG[dept], force=force)
    else:
        amazon.stream_all_meta(workers=workers, force=force)


@app.command()
def build(quota: int = 6000, tail_frac: float = 0.3, seed: int = 7, min_user_interactions: int = 5) -> None:
    """Assemble items, categories, users, interactions and the temporal split."""
    from reco.data import amazon

    stats = amazon.build(quota=quota, tail_frac=tail_frac, seed=seed, min_user_interactions=min_user_interactions)
    typer.echo(json.dumps({k: stats[k] for k in ("items", "users", "interactions", "density", "time_range")}, indent=2))


@app.command(name="all")
def run_all(quota: int = 6000, oversample: float = 5.0, workers: int = 3) -> None:
    """ratings -> candidates -> meta -> build."""
    from reco.data import amazon

    amazon.fetch_ratings()
    amazon.select_candidates(quota=quota, oversample=oversample)
    amazon.stream_all_meta(workers=workers)
    amazon.build(quota=quota)
