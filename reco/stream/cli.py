"""`reco stream ...`: the local MLOps profile's event stream (docs/mlops.md).

Needs the `mlops` dependency group (`uv sync --group train --group mlops`) and the broker of the
`streaming` Compose profile.
"""

from __future__ import annotations

import os
import time

import typer

app = typer.Typer(no_args_is_help=True, help="Event stream: Kafka topics, the lake writer, backfill.")

DEFAULT_BOOTSTRAP = "127.0.0.1:9092"


def _bootstrap(value: str) -> str:
    return value or os.environ.get("RECO_KAFKA_BOOTSTRAP", "") or DEFAULT_BOOTSTRAP


def _log(msg: str) -> None:
    typer.echo(f"[{time.strftime('%H:%M:%S')}] {msg}")


@app.command()
def topics(bootstrap: str = "", partitions: int = 3) -> None:
    """Create the two topics on the broker when they are missing."""
    from reco.stream.worker import ensure_topics

    for topic, state in ensure_topics(_bootstrap(bootstrap), partitions).items():
        typer.echo(f"{topic}: {state}")


@app.command()
def worker(
    bootstrap: str = "",
    lake: str = typer.Option("", help="Lake root. Default: data/lake."),
    idle_exit: float = typer.Option(0.0, help="Stop after this many seconds without a message. 0 = run on."),
    max_records: int = 2000,
) -> None:
    """Consume both topics and write the Parquet lake. Stop with Ctrl+C; it resumes where it committed."""
    from pathlib import Path

    from reco.stream.lake import LakeWriter
    from reco.stream.worker import KafkaSource, StreamWorker

    source = KafkaSource(_bootstrap(bootstrap))
    w = StreamWorker(source, LakeWriter(Path(lake) if lake else None), max_records=max_records)
    _log(f"lake writer on {_bootstrap(bootstrap)} -> {w.lake.root}")
    try:
        totals = w.run(idle_exit_s=idle_exit or None, log=_log)
    except KeyboardInterrupt:
        totals = w.totals
    _log(
        f"stopped: {totals.records} messages, {totals.rows} rows, {len(totals.files)} file(s), "
        f"{totals.unreadable} unreadable"
    )


@app.command()
def backfill(
    bootstrap: str = "",
    since_hours: float = typer.Option(24.0, help="Re-send events of the last N hours from the database."),
    limit: int = typer.Option(0, help="At most this many events per table. 0 = all in the range."),
) -> None:
    """Send impressions and outcomes that are in the database to the stream again.

    For closing a gap after the broker was away. Impressions keep their request id as the event id,
    so the lake's models de-duplicate them; outcomes are keyed by their database id.
    """
    from reco.stream.backfill import backfill as run

    sent = run(_bootstrap(bootstrap), since_hours=since_hours, limit=limit or None)
    typer.echo(
        f"sent {sent['impression']} impressions and {sent['outcome']} outcomes; unsent {sent['unsent']}"
    )


@app.command()
def status(lake: str = typer.Option("", help="Lake root. Default: data/lake.")) -> None:
    """Rows, files and day range of the lake's two tables."""
    from pathlib import Path

    from reco.stream.lake import LakeWriter

    for table, s in LakeWriter(Path(lake) if lake else None).summary().items():
        typer.echo(
            f"{table}: {s['rows']:,} rows in {s['files']} file(s), {s['bytes'] / 1e6:.2f} MB, "
            f"days {s['first_day']} to {s['last_day']}"
        )


@app.command()
def models(
    lake: str = typer.Option("", help="Lake root. Default: data/lake."),
    warehouse: str = typer.Option(
        "", help="DuckDB file to build into. Default: artifacts/lake/warehouse.duckdb."
    ),
) -> None:
    """Build the dbt models over the lake and run their tests (pipelines/dbt)."""
    from pathlib import Path

    from reco.stream.models import run_models

    result = run_models(Path(lake) if lake else None, Path(warehouse) if warehouse else None)
    for node in result["nodes"]:
        typer.echo(f"{node['status']:8s} {node['type']:6s} {node['name']} ({node['seconds']}s)")
    if result["error"]:
        typer.echo(result["error"])
    typer.echo(f"{'ok' if result['success'] else 'FAILED'}: {result['warehouse']}")
    if not result["success"]:
        raise typer.Exit(code=1)


@app.command()
def report(
    bootstrap: str = "",
    lake: str = typer.Option("", help="Lake root. Default: data/lake."),
    warehouse: str = typer.Option("", help="DuckDB file. Default: artifacts/lake/warehouse.duckdb."),
) -> None:
    """Write the Lab page "Event pipeline": stream, lake, dbt models and feature store as they are now."""
    from pathlib import Path

    from reco.ops.labdoc import write_document
    from reco.stream import report as r

    found = r.collect(
        _bootstrap(bootstrap), Path(lake) if lake else None, Path(warehouse) if warehouse else None
    )
    doc = r.lab_document(found)
    typer.echo(doc["data"]["summary"])
    typer.echo(str(write_document(doc)))
