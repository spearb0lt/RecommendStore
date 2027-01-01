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
def meta(
    dept: str = typer.Option("", help="one department slug; empty for all"),
    workers: int = 3,
    force: bool = False,
) -> None:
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

    stats = amazon.build(
        quota=quota, tail_frac=tail_frac, seed=seed, min_user_interactions=min_user_interactions
    )
    typer.echo(
        json.dumps(
            {k: stats[k] for k in ("items", "users", "interactions", "density", "time_range")}, indent=2
        )
    )


@app.command(name="all")
def run_all(quota: int = 6000, oversample: float = 5.0, workers: int = 3) -> None:
    """ratings -> candidates -> meta -> build."""
    from reco.data import amazon

    amazon.fetch_ratings()
    amazon.select_candidates(quota=quota, oversample=oversample)
    amazon.stream_all_meta(workers=workers)
    amazon.build(quota=quota)


@app.command()
def validate(
    root: str = typer.Option(
        "", help="directory holding the processed Parquet files; default data/processed"
    ),
    as_json: bool = typer.Option(False, "--json", help="print the full report as JSON"),
) -> None:
    """Check the processed Parquet files against their schemas; exit 1 on any failure."""
    from pathlib import Path

    from reco.data.schemas import validate_processed

    report = validate_processed(Path(root) if root else None)
    if as_json:
        typer.echo(json.dumps(report.to_dict(), indent=2))
    else:
        for name, n in report.rows.items():
            typer.echo(f"{name:<13}{n:>12,} rows")
        for r in report.failed:
            typer.echo(f"FAIL  {r.table:<13}{r.check}  ({r.failures:,} failures) {r.detail}")
        typer.echo(
            f"{len(report.results) - len(report.failed)} of {len(report.results)} checks passed: "
            + ("OK" if report.ok else "FAILED")
        )
    if not report.ok:
        raise typer.Exit(1)


@app.command("overlap-2018")
def overlap_2018(
    workers: int = 3,
    category: list[str] = typer.Option([], help="2018 category file(s) to read; default all nine"),
    children: bool = typer.Option(True, help="also match child ASINs when item_asins.parquet exists"),
    name: str = typer.Option("overlap2018", help="output name under data/interim"),
    max_lines: int = typer.Option(0, help="stop each file after this many lines (0 = whole file)"),
    universe: bool = typer.Option(True, help="also compare also_buy targets with the local 2023 5-core IDs"),
) -> None:
    """Measure how much of the 2018 also_buy / also_view signal lands inside the catalog (streamed)."""
    from reco.data import amazon2018

    stats = amazon2018.run(
        categories=category or amazon2018.CATEGORIES_2018,
        workers=workers,
        max_lines=max_lines or None,
        universe=universe,
        use_children=children,
        name=name,
    )
    typer.echo(json.dumps({k: v for k, v in stats.items() if k != "sources"}, indent=2))


@app.command()
def audit(
    image_sample: int = typer.Option(200, help="items whose image URLs are HEAD-checked"),
    check_images: bool = typer.Option(True, help="run the live image check (needs network)"),
    sequential: bool = typer.Option(True, help="run the sequential-structure test (about a minute)"),
    seed: int = 0,
) -> None:
    """Audit data quality; write docs/data-card.md and the Lab document artifacts/lab/data_card.json."""
    from reco.data import audit as audit_mod

    result = audit_mod.audit(
        image_sample=image_sample, check_images=check_images, sequential=sequential, seed=seed
    )
    card, lab = audit_mod.write(result)
    o = result["overview"]
    typer.echo(f"{o['items']:,} items, {o['users']:,} users, {o['interactions']:,} interactions")
    if "validation" in result:
        v = result["validation"]
        typer.echo(f"schema validation: {v['checks']} checks, {'OK' if v['ok'] else 'FAILED'}")
    live = result["images"].get("live_check")
    if live:
        typer.echo(
            f"image check: large {live['large']['ok']}/{live['large']['checked']}, "
            f"hires {live['hires']['ok']}/{live['hires']['checked']}"
        )
    if "sequential" in result:
        s = result["sequential"]
        rel = s["relative_change_vs_true"]["shuffled_input"]
        detail = (
            "undefined: the true-order arm has no hits"
            if rel["value"] is None
            else f"{100 * rel['value']:+.1f}% [{100 * rel['ci_low']:+.1f}%, {100 * rel['ci_high']:+.1f}%]"
        )
        typer.echo(
            f"sequential test: {s['verdict']} (HitRate@{s['k']} change when the input is shuffled: {detail})"
        )
    typer.echo(f"wrote {card}")
    typer.echo(f"wrote {lab}")


@app.command()
def reviews(
    dept: str = typer.Option("", help="one department slug; empty for all eight (27.3 GB of download)"),
    per_item: int = typer.Option(20, help="reviews kept per item (most helpful, then most recent)"),
    min_chars: int = typer.Option(20, help="shortest review text kept"),
    max_chars: int = typer.Option(2000, help="review text is cut at this length"),
    max_bytes: int = typer.Option(0, help="stop each file after this many compressed bytes (0 = whole file)"),
    force: bool = typer.Option(False, help="re-read departments whose part file already answers this call"),
    reclean: bool = typer.Option(
        False, help="download nothing: apply the current text rules to the saved parts and merge again"
    ),
) -> None:
    """Stream the review files, keep reviews of catalog items, write data/processed/reviews.parquet."""
    from reco.data import reviews as reviews_mod

    if reclean:
        manifest = reviews_mod.reclean_parts()
        c = manifest["recleaned"]
        typer.echo(
            f"recleaned {c['parts']} parts, {c['rows']:,} reviews: text changed in {c['text_changed']:,}, "
            f"title in {c['title_changed']:,}; {c['below_min_chars']:,} now shorter than the minimum (kept)"
        )
        typer.echo(
            f"reviews.parquet: {manifest['rows']:,} reviews for {manifest['items_with_reviews']:,} items, "
            f"{manifest['bytes'] / 1e6:.1f} MB"
        )
        return
    manifest = reviews_mod.run(
        depts=[dept] if dept else None,
        per_item=per_item,
        min_chars=min_chars,
        max_chars=max_chars,
        max_bytes=max_bytes or None,
        force=force,
    )
    typer.echo(
        f"reviews.parquet: {manifest['rows']:,} reviews for {manifest['items_with_reviews']:,} items, "
        f"{manifest['bytes'] / 1e6:.1f} MB, departments {', '.join(manifest['departments'])}"
        + ("" if manifest["complete"] else " (PARTIAL: not every department was read in full)")
    )


@app.command("bench-retailrocket")
def bench_retailrocket(
    archive: str = typer.Option(
        "", help="path to archive.zip; default data/benchmarks/retailrocket/raw/archive.zip"
    ),
    keep_raw: bool = typer.Option(False, help="keep the archive and the extracted CSV files"),
) -> None:
    """Prepare the RetailRocket benchmark (downloads the 305 MB archive if it is not there)."""
    from pathlib import Path

    from reco.data.benchmarks import retailrocket

    manifest = retailrocket.prepare(Path(archive) if archive else None, keep_raw=keep_raw)
    typer.echo(
        json.dumps(
            {k: manifest[k] for k in ("steps", "split", "raw_counts", "raw_counts_match_published")}, indent=2
        )
    )


@app.command("bench-rees46")
def bench_rees46(
    csv: list[str] = typer.Option(..., help="REES46-format CSV or CSV.GZ file(s)"),
    name: str = typer.Option("rees46", help="output directory name under data/benchmarks"),
    user_sample_pct: int = typer.Option(100, help="percentage of users kept (all events of a kept user)"),
) -> None:
    """Convert REES46-format event files to the common event schema."""
    from pathlib import Path

    from reco.data.benchmarks import rees46

    manifest = rees46.build([Path(c) for c in csv], name=name, user_sample_pct=user_sample_pct)
    typer.echo(json.dumps({k: manifest[k] for k in ("steps", "split")}, indent=2))
    typer.echo(json.dumps(manifest["stats"]["by_event"]))
