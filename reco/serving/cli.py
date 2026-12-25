"""`reco serve ...` commands: run the API, migrate the database, load the catalog, build personas."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import typer

from reco import config

app = typer.Typer(no_args_is_help=True, help="Serving: API, database, catalog, personas.")


@app.command()
def api(host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    """Run the API with uvicorn."""
    import uvicorn

    uvicorn.run("recoapi.main:app", host=host, port=port, reload=reload, log_level="info")


@app.command()
def demo(
    host: str = "127.0.0.1",
    port: int = 8000,
    workdir: Path | None = typer.Option(
        None, help="where the SQLite file and fitted models go (default: a temporary directory)"
    ),
) -> None:
    """Run the API over a small made-up catalog: no dataset, no artifacts, no Postgres, no keys."""
    import uvicorn
    from recoapi.demo import create_demo_app

    typer.echo("Building the demo store (a made-up catalog of 240 products; a few seconds)...")
    uvicorn.run(create_demo_app(workdir), host=host, port=port, log_level="info")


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


@app.command("load-reviews")
def load_reviews(
    prune: bool = typer.Option(True, help="delete rows of the loaded items that the file no longer contains"),
) -> None:
    """Load data/processed/reviews.parquet into the database (upsert by review id)."""
    from recoapi.db import make_engine, make_session_factory
    from recoapi.loader import load_reviews as load
    from recoapi.settings import get_settings

    engine = make_engine(get_settings().database_url)
    counts = load(make_session_factory(engine), prune=prune)
    engine.dispose()
    typer.echo(
        f"loaded {counts['reviews']:,} reviews for {counts['items']:,} items "
        f"(skipped {counts['skipped_unknown_item']:,} for unknown items, pruned {counts['pruned']:,} stale rows)"
    )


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


@app.command("export-topk")
def export_topk(
    models: str = typer.Option(..., help="Comma-separated model names."),
    k: int = typer.Option(100, help="Neighbours kept per item."),
) -> None:
    """Precompute each model's item-to-item table and save it as `<model>_i2i`."""
    from reco.serving import export

    for name in (m.strip() for m in models.split(",") if m.strip()):
        r = export.export_topk(name, k=k)
        typer.echo(f"{r['model']}: {r['nnz']:,} entries, {r['mb']} MB, {r['seconds']}s")


@app.command("export-faiss")
def export_faiss(
    models: str = typer.Option(
        "", help="Comma-separated model names. Default: every model with item embeddings."
    ),
) -> None:
    """Build flat and HNSW indexes over item embeddings and measure them against exact search."""
    from reco.serving import export

    names = [m.strip() for m in models.split(",") if m.strip()] or export.embedding_models()
    for name in names:
        r = export.export_faiss(name)
        ms, rec = r["ms_per_query"], r["recall_vs_exact"]
        typer.echo(
            f"{name}: {r['n_items']:,} x {r['dim']} ({r['metric']})  ms/query numpy {ms['numpy']} | flat "
            f"{ms['faiss_flat']} | hnsw {ms['faiss_hnsw']}  hnsw recall@10 {rec['faiss_hnsw@10']}"
        )


@app.command()
def pack(
    out: Path = typer.Option(
        None, help="Where to write it. Default: artifacts/pack/<profile> (gitignored, like all artifacts)."
    ),
    profile: str = typer.Option("live", help="The deployment profile whose models are packed."),
    check: bool = typer.Option(
        False, help="Verify an existing pack against its manifest and change nothing."
    ),
) -> None:
    """Collect exactly the files an API process of a deployment profile reads: the catalog, the
    models the profile publishes, the personas and the Lab documents. The directory has the layout
    of the project root, to be mounted into the serving container or baked into a private image
    (docs/deploy.md). It is derived from the dataset: never commit or publish it."""
    from reco.serving import pack as packer

    out = out or config.ARTIFACTS / "pack" / (profile or "all")
    if check:
        problems = packer.verify(out)
        for problem in problems:
            typer.echo(problem)
        typer.echo(f"{out}: {'intact' if not problems else f'{len(problems)} problem(s)'}")
        raise typer.Exit(1 if problems else 0)
    manifest = packer.build(out, profile=profile)
    typer.echo(
        f"{len(manifest['files'])} files, {manifest['bytes'] / 1e6:.1f} MB, {len(manifest['models'])} models, "
        f"dataset {manifest['dataset_version']} -> {out}"
    )
    for model in manifest["missing_models"]:
        typer.echo(f"  not on this disk, so not packed: {model}")
