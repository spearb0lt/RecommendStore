"""`reco serve ...` commands: run the API, migrate the database, load the catalog, build personas."""

from __future__ import annotations

import subprocess
import sys

import typer

from reco import config

app = typer.Typer(no_args_is_help=True, help="Serving: API, database, catalog, personas.")


@app.command()
def api(host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    """Run the API with uvicorn."""
    import uvicorn

    uvicorn.run("recoapi.main:app", host=host, port=port, reload=reload, log_level="info")


@app.command()
def migrate(revision: str = "head") -> None:
    """Apply database migrations (Alembic)."""
    ini = config.ROOT / "apps" / "api" / "alembic.ini"
    raise SystemExit(subprocess.call([sys.executable, "-m", "alembic", "-c", str(ini), "upgrade", revision]))


@app.command("load-catalog")
def load_catalog() -> None:
    """Load items and categories from data/processed into the database (upsert)."""
    from recoapi.db import make_engine, make_session_factory
    from recoapi.loader import load_catalog as load
    from recoapi.settings import get_settings

    engine = make_engine(get_settings().database_url)
    counts = load(make_session_factory(engine))
    engine.dispose()
    typer.echo(f"loaded {counts['items']:,} items and {counts['categories']:,} categories")


@app.command()
def personas(seed: int = 11) -> None:
    """Pick the dataset shoppers offered in the persona switcher."""
    from reco.serving.personas import write_personas

    path = write_personas(seed=seed)
    import json

    doc = json.loads(path.read_text(encoding="utf-8"))
    typer.echo(f"{len(doc['personas'])} personas -> {path}")
    for p in doc["personas"]:
        typer.echo(f"  {p['id']:>2}  {p['label'][:60]:<60} {p['description']}")
