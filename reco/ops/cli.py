"""`reco ops ...` commands: promotion gate, promotion edit, drift report, load test."""

from __future__ import annotations

import json

import typer

app = typer.Typer(
    no_args_is_help=True, help="Operations: promotion gate, champion / challenger, drift report, load test."
)

EXIT = {"pass": 0, "fail": 1, "incomplete": 2}


def _dataset_version() -> str:
    from reco import config

    path = config.PROCESSED / "manifest.json"
    if not path.is_file():
        return ""
    try:
        return str(json.loads(path.read_text(encoding="utf-8")).get("dataset_version", ""))
    except (OSError, json.JSONDecodeError):
        return ""


def _champion(against: str, surface: str | None = None) -> tuple[str | None, str]:
    from reco.ops import gate as g
    from reco.serving.policy import load_policies

    if against == "none":
        return None, "no champion (coverage is not checked)"
    if against != "champion":
        return against, "named on the command line"
    return g.champion_model(g.load_config(), load_policies(), surface)


@app.command()
def gate(
    model: str = typer.Option(..., help="A model with a test row under artifacts/eval/test."),
    against: str = typer.Option(
        "champion", help="'champion' (as configs/gate.yaml resolves it), a model name, or 'none'."
    ),
    measure: bool = typer.Option(
        False, help="First time the model in the serving engine (p95 latency, resident memory) and store it."
    ),
    allow_unchecked: bool = typer.Option(
        False, help="Exit 0 when nothing failed but a rule was not checked."
    ),
) -> None:
    """Check one model against the promotion gate. Exit code: 0 pass, 1 fail, 2 incomplete."""
    from reco.ops import gate as g

    cfg = g.load_config()
    if measure:
        from reco.ops import measure as m

        result = m.measure(model)
        typer.echo(
            f"measured {model}: p95 {result['serving_p95_ms']} ms over {result['requests']} slates of "
            f"{result['k']}, resident {result['resident_mb']} MB -> {m.store(result)}"
        )
    champion, how = _champion(against)
    verdict = g.check(model, g.load_rows(), cfg, champion)
    typer.echo(f"baseline: {cfg.baseline}; champion: {champion or 'none'} ({how})")
    typer.echo(g.format_table(verdict))
    code = EXIT[verdict.verdict]
    raise typer.Exit(0 if code == 2 and allow_unchecked else code)


@app.command("gate-report")
def gate_report() -> None:
    """Write artifacts/lab/gate.json: the verdict of every model that has a test row."""
    from reco.ops import gate as g
    from reco.ops.labdoc import write_document

    cfg = g.load_config()
    rows = g.load_rows()
    champion, how = _champion("champion")
    verdicts = [g.check(name, rows, cfg, champion) for name in sorted(rows)]
    for v in verdicts:
        failed = [r.rule.split(":")[0] for r in v.rules if r.state == g.FAIL]
        typer.echo(f"  {v.model:20s} {v.verdict:10s} {'failed: ' + ', '.join(failed) if failed else ''}")
    path = write_document(g.lab_document(verdicts, rows, cfg, champion, how, _dataset_version()))
    typer.echo(str(path))


@app.command()
def promote(
    surface: str = typer.Option(..., help="The surface whose challenger would become the default."),
) -> None:
    """Print (never apply) the edit that makes a surface's challenger its champion, after checking
    the gate for every model the challenger policy uses. Exit code: 0 pass, 1 fail, 2 incomplete."""
    from reco.ops import gate as g
    from reco.ops.rollout import load_rollouts, promotion_edit
    from reco.serving.policy import SURFACES, load_policies

    if surface not in SURFACES:
        raise typer.BadParameter(f"unknown surface {surface}")
    book = load_policies()
    defaults = {s: book.default_for(s) for s in SURFACES}
    rollouts = load_rollouts(policies=set(book.policies), defaults=defaults, strict=False)
    for problem in rollouts.problems:
        typer.echo(f"configs/rollout.yaml: dropped {problem}")
    rollout = rollouts.rollouts.get(surface)
    if rollout is None:
        typer.echo(f"configs/rollout.yaml names no challenger for {surface}.")
        raise typer.Exit(2)
    champion_policy = defaults[surface]
    challenger = book.get(rollout.challenger)
    assert challenger is not None  # load_rollouts checked it against the policy book
    cfg = g.load_config()
    rows = g.load_rows()
    champion, how = g.champion_model(cfg, book, surface)
    typer.echo(
        f"surface {surface}: champion {champion_policy}, challenger {challenger.id} (mode {rollout.mode})"
    )
    typer.echo(f"gate baseline: {cfg.baseline}; coverage is compared with {champion or 'none'} ({how})")
    verdicts = [g.check(model, rows, cfg, champion) for model in challenger.models]
    for v in verdicts:
        typer.echo(g.format_table(v))
    states = {v.verdict for v in verdicts}
    overall = "fail" if "fail" in states else ("incomplete" if "incomplete" in states else "pass")
    typer.echo(f"gate for {challenger.id}: {overall.upper()}")
    if overall == "fail":
        typer.echo("No edit is proposed: a model of the challenger failed the gate.")
        raise typer.Exit(1)
    if overall == "incomplete":
        typer.echo(
            "The gate is incomplete: nothing failed, but a rule could not be checked. Read the lines above."
        )
    typer.echo("")
    typer.echo("The edit that would promote the challenger. Nothing has been changed:")
    typer.echo("")
    typer.echo(promotion_edit(surface, champion_policy, challenger.id))
    typer.echo("")
    typer.echo(
        "Applying it is a human edit of the two files and a restart of the API; the gateway reads both "
        "files once, at start."
    )
    raise typer.Exit(EXIT[overall])


@app.command()
def drift(
    sample_rows: int = typer.Option(0, help="Override drift.sample_rows from configs/monitors.yaml."),
) -> None:
    """Write artifacts/lab/drift.json: the training period against the validation and test periods."""
    import dataclasses

    from reco.ops import drift as d
    from reco.ops.labdoc import write_document

    cfg = d.load_config()
    if sample_rows:
        cfg = dataclasses.replace(cfg, sample_rows=sample_rows)
    report = d.build_report(d.collect(cfg=cfg), cfg)
    for current, features in report["comparisons"].items():
        typer.echo(f"train vs {current}:")
        for f in features:
            stats = ", ".join(f"{k} {v:.4g}" for k, v in f["stats"].items() if k not in ("chi2", "dof"))
            typer.echo(f"  {f['feature']:18s} {f['level']:9s} {stats}")
    typer.echo(str(write_document(d.lab_document(report))))


@app.command("check-images")
def check_images(
    sample: int = typer.Option(400, help="Catalog items to check (a seeded sample of those with a photo)."),
    seed: int = 0,
    workers: int = typer.Option(4, help="Parallel requests. Keep it small: this asks someone else's server."),
    timeout: float = typer.Option(8.0, help="Seconds to wait for one answer."),
) -> None:
    """Ask the image host for the headers of a sample of product photos and write
    artifacts/lab/image_links.json, which the monitor dead_image_share reads. No image is downloaded."""
    from reco.ops import images
    from reco.serving.catalog import Catalog

    catalog = Catalog.load()
    urls = catalog.image
    items = images.sample_items(urls, sample, seed)
    probe, close = images.http_probe(timeout)
    try:
        rows = images.check(items, urls, probe, workers)
    finally:
        close()
    report = images.build_report(rows, sum(1 for u in urls if u), len(urls), seed, _dataset_version())
    path = images.store(report)
    share = "n/a" if report["dead_share"] is None else f"{report['dead_share']:.2%}"
    typer.echo(
        f"{report['sampled']:,} sampled: {report['alive']:,} alive, {report['dead']:,} dead, "
        f"{report['unreachable']:,} unreachable; dead share {share}; statuses {report['by_status']}"
    )
    if report["items_without_image"]:
        typer.echo(f"{report['items_without_image']:,} catalog items have no image URL at all (not checked)")
    typer.echo(str(path))


@app.command()
def loadtest(
    base_url: str = typer.Option("http://127.0.0.1:8000", help="The API to drive."),
    threads: int = typer.Option(4, min=1, max=64),
    seconds: float = typer.Option(30.0, min=1.0, max=3600.0),
    rps: float = typer.Option(
        8.0, min=0.0, help="Total request rate; 0 runs flat out (needs an API with a higher rate limit)."
    ),
    note: str = typer.Option("", help="The conditions of the run, in your words; shown on the results page."),
    seed: int = 0,
) -> None:
    """Drive loadtest/scenario.py against a running API and write artifacts/lab/loadtest.json."""
    from reco.ops import loadtest as lt
    from reco.ops.labdoc import write_document

    summary = lt.summarise(lt.run(base_url, threads=threads, seconds=seconds, rps=rps, seed=seed))
    typer.echo(
        f"{summary['requests']} requests in {summary['elapsed_s']} s = {summary['rps']} rps, "
        f"errors {summary['error_rate']:.1%}, statuses {summary['statuses']}"
    )
    for row in [summary["overall"], *summary["endpoints"]]:
        typer.echo(
            f"  {row['endpoint']:48s} n={row['requests']:4d} err={row['error_rate']:.1%} "
            f"p50={row['p50_ms']} p95={row['p95_ms']} p99={row['p99_ms']} ms"
        )
    typer.echo(str(write_document(lt.lab_document(summary, note))))
