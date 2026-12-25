"""`reco features ...`: the feature store of the local MLOps profile (docs/mlops.md).

Needs the `mlops` dependency group and a warehouse built by `reco stream models`.
"""

from __future__ import annotations

from datetime import UTC, datetime

import typer

app = typer.Typer(no_args_is_help=True, help="Feature store: export, register, load and read features.")

ONLINE = typer.Option("sqlite", help="Online store: sqlite (a file) or valkey (the Compose core profile).")


@app.command()
def refresh(online: str = ONLINE) -> None:
    """Export the two feature tables from the warehouse, register the definitions and load the
    online store with the rows of the last two days."""
    from reco.pipeline import steps

    done = steps.refresh_features(online=online)
    typer.echo(
        f"views {', '.join(done['views'])}; online store {done['online']} loaded for "
        f"{done['window_start']} to {done['window_end']}"
    )


@app.command()
def item(
    items: str = typer.Argument(..., help="Comma-separated item ids."),
    at: str = typer.Option("", help="An instant (ISO 8601) for a point-in-time read. Empty = online, now."),
    online: str = ONLINE,
) -> None:
    """Read item features: from the online store, or as of an instant from the offline store."""
    from reco.features import store as fs

    ids = [int(i) for i in items.split(",") if i.strip()]
    if not ids:
        raise typer.BadParameter("give at least one item id")
    store = fs.open_store(online=online)
    if not at:
        got = fs.online_item(store, ids)
        for i, item_id in enumerate(got["item"]):
            values = ", ".join(f"{k} {got[k][i]}" for k in fs.ITEM_FEATURES)
            typer.echo(f"item {item_id}: {values}")
        return
    instant = datetime.fromisoformat(at)
    instant = instant if instant.tzinfo else instant.replace(tzinfo=UTC)
    frame = fs.historical_items(store, ids, [instant] * len(ids))
    typer.echo(frame.to_string(index=False))


@app.command()
def visitor(
    visitors: str = typer.Argument(..., help="Comma-separated visitor ids."), online: str = ONLINE
) -> None:
    """Read visitor features from the online store."""
    from reco.features import store as fs

    ids = [v.strip() for v in visitors.split(",") if v.strip()]
    if not ids:
        raise typer.BadParameter("give at least one visitor id")
    got = fs.online_visitor(fs.open_store(online=online), ids)
    for i, visitor_id in enumerate(got["visitor_id"]):
        values = ", ".join(f"{k} {got[k][i]}" for k in fs.VISITOR_FEATURES)
        typer.echo(f"visitor {visitor_id}: {values}")
