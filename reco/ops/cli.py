"""`reco ops ...` commands: promotion gate, promotion edit, drift report, load test."""

from __future__ import annotations

import json

import typer

app = typer.Typer(
    no_args_is_help=True, help="Operations: promotion gate, champion / challenger, drift report, load test."
)

EXIT = {"pass": 0, "fail": 1, "incomplete": 2}


def _profile_name() -> str:
    """The deployment profile this checkout's commands act under, as `_deployed_book` reads it."""
    from reco import config

    return config.local_setting("RECO_PROFILE") or "local"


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


@app.command("measure-policy")
def measure_policy(
    policy: str = typer.Option(..., help="A policy id from configs/policies.yaml."),
    requests: int = typer.Option(300, min=20),
    k: int = typer.Option(20, min=1, max=60),
    surface: str = "home_for_you",
    seed: int = 0,
) -> None:
    """Time a whole policy in a fresh serving engine: p50, p95 and p99 of the engine time, and the
    resident memory with the catalog and that policy's models loaded (the budgets of PLAN.md 10.5)."""
    from reco.ops import measure as m

    result = m.measure_policy(policy, requests=requests, seed=seed, k=k, surface=surface)
    typer.echo(
        f"{policy}: p50 {result['serving_p50_ms']} ms, p95 {result['serving_p95_ms']} ms, "
        f"p99 {result['serving_p99_ms']} ms over {result['requests']} slates of {k} "
        f"({result['served_by_model']} served by the policy itself); resident {result['resident_mb']} MB "
        f"with {len(result['models'])} model(s) -> {m.store(result)}"
    )


@app.command("measure-profile")
def measure_profile(
    profile: str = typer.Option("local", help="A deployment profile: local or live."),
    requests: int = typer.Option(40, min=5, help="Requests per surface."),
    seed: int = 0,
) -> None:
    """Serve every surface with its default policy in one fresh engine and report the resident
    memory with that whole default set loaded, and each surface's p95 (PLAN.md 10.5)."""
    from reco.ops import measure as m

    result = m.measure_profile(profile, requests=requests, seed=seed)
    for surface, row in result["surfaces"].items():
        served = ", ".join(f"{k} {v}" for k, v in row["served_by"].items())
        typer.echo(
            f"  {surface:22s} {row['default_policy']:16s} p50 {row['serving_p50_ms']:7.2f} ms  "
            f"p95 {row['serving_p95_ms']:7.2f} ms  served by: {served}"
        )
    typer.echo(
        f"profile {profile}: resident {result['resident_mb']} MB with {len(result['models_loaded'])} "
        f"model(s) loaded ({', '.join(result['models_loaded'])}); slowest surface p95 "
        f"{result['slowest_p95_ms']} ms -> {m.store(result)}"
    )


@app.command("measure-fill")
def measure_fill(
    surface: str = typer.Option(..., help="The surface."),
    policy: list[str] = typer.Option(
        [], help="A policy to measure; repeat it. Default: the surface's champion and its challenger."
    ),
    requests: int = typer.Option(2000, min=50, help="Requests per policy; every policy gets the same ones."),
    seed: int = 0,
) -> None:
    """Serve a surface with its champion and its challenger through the serving engine and store
    how often each was short of a full slate. The promotion commands read the result."""
    from reco.ops import fill as f
    from reco.ops import measure as m
    from reco.serving.catalog import Catalog
    from reco.serving.engine import Engine, ModelStore
    from reco.serving.policy import SURFACES

    if surface not in SURFACES:
        raise typer.BadParameter(f"unknown surface {surface}")
    book = _deployed_book()
    champion = book.default_for(surface)
    names = list(policy)
    if not names:
        _, rollouts = _deployed_rollouts(book)
        rollout = rollouts.rollouts.get(surface)
        names = [champion] + ([rollout.challenger] if rollout else [])
    for name in names:
        if book.get(name) is None:
            raise typer.BadParameter(f"unknown policy {name}")
    engine = Engine(Catalog.load(), book, ModelStore(only=book.published))
    for name in names:
        # only a surface's own default may be served without one of its models (and is measured so)
        if name != champion and (missing := engine.missing_models(name)):
            typer.echo(f"{name} needs models that are not saved or not published here: {sorted(missing)}")
            raise typer.Exit(1)
    histories = [] if SURFACES[surface].seed == "anchor" else m.sample_histories(requests, seed)
    for name in names:
        result = f.measure(engine, surface, name, histories, requests=requests, seed=seed)
        result["dataset_version"] = _dataset_version()
        result["profile"] = _profile_name()
        typer.echo(
            f"{surface}, {name}: short of a full slate on {result['short']:.1%} of {result['requests']:,} "
            f"requests ({result['asked_with']}); fewer items than the surface shows on {result['fewer']:.1%}, "
            f"none on {result['empty']:.1%} -> {f.store(result)}"
        )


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


def _gate_policy(policy, surface: str, champion_policy: str | None = None) -> str:
    """Print the gate's verdict for every model a policy uses, then for the policy on the surface
    (how often it is short of a full slate, against `champion_policy`); return pass, fail or
    incomplete."""
    from reco.ops import fill as f
    from reco.ops import gate as g

    cfg = g.load_config()
    rows = g.load_rows()
    book = _deployed_book()
    champion, how = g.champion_model(cfg, book, surface)
    typer.echo(f"gate baseline: {cfg.baseline}; coverage is compared with {champion or 'none'} ({how})")
    verdicts = [g.check(model, rows, cfg, champion) for model in policy.models]
    if cfg.max_short_increase is not None:
        against = book.get(champion_policy or book.default_for(surface))
        filled = f.rule(
            surface, policy, against, cfg, dataset_version=_dataset_version(), profile=_profile_name()
        )
        state = {g.PASS: g.PASS, g.FAIL: g.FAIL}.get(filled.state, g.INCOMPLETE)
        verdicts.append(g.Verdict(model=f"{policy.id} on {surface}", verdict=state, rules=(filled,)))
    for v in verdicts:
        typer.echo(g.format_table(v))
    states = {v.verdict for v in verdicts}
    overall = "fail" if "fail" in states else ("incomplete" if "incomplete" in states else "pass")
    typer.echo(f"gate for {policy.id}: {overall.upper()}")
    return overall


@app.command()
def promote(
    surface: str = typer.Option(..., help="The surface whose challenger would become the default."),
) -> None:
    """Print (never apply) the edit that makes a surface's challenger its champion, after checking
    the gate for every model the challenger policy uses. Exit code: 0 pass, 1 fail, 2 incomplete."""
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
    typer.echo(
        f"surface {surface}: champion {champion_policy}, challenger {challenger.id} (mode {rollout.mode})"
    )
    overall = _gate_policy(challenger, surface, champion_policy)
    if overall == "fail":
        typer.echo("No edit is proposed: the challenger failed the gate.")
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
    journeys_per_visitor: int = typer.Option(
        0, min=0, help="A thread starts over as a new visitor after this many journeys. 0 = never."
    ),
    behind_tls: bool = typer.Option(
        False,
        help="For a live-profile API reached over plain http on this machine: send its Secure session "
        "cookie back, as a browser behind the host's TLS proxy would.",
    ),
) -> None:
    """Drive loadtest/scenario.py against a running API and write artifacts/lab/loadtest.json."""
    from reco.ops import loadtest as lt
    from reco.ops.labdoc import write_document

    summary = lt.summarise(
        lt.run(
            base_url,
            threads=threads,
            seconds=seconds,
            rps=rps,
            seed=seed,
            journeys_per_visitor=journeys_per_visitor,
            behind_tls=behind_tls,
        )
    )
    if summary["cookieless_visitors"]:
        typer.echo(
            f"note: {summary['cookieless_visitors']} of {summary['visitors']} visitors never sent a cookie back "
            "(a Secure cookie over plain http): every request was a new visitor. See --behind-tls."
        )
    typer.echo(
        f"{summary['requests']} requests in {summary['elapsed_s']} s = {summary['rps']} rps, "
        f"errors {summary['error_rate']:.1%}, statuses {summary['statuses']}"
    )
    for row in [summary["overall"], *summary["endpoints"]]:
        typer.echo(
            f"  {row['endpoint']:48s} n={row['requests']:4d} err={row['error_rate']:.1%} "
            f"p50={row['p50_ms']} p95={row['p95_ms']} p99={row['p99_ms']} ms"
        )
    lt.remember("runner", {"summary": summary, "note": note})
    typer.echo(str(write_document(lt.lab_document(summary, note, lt.remembered("locust")))))


@app.command("locust-report")
def locust_report(
    csv_prefix: str = typer.Option(
        ..., help="The PREFIX given to `locust --headless --csv PREFIX` (PREFIX_stats.csv is read)."
    ),
    note: str = typer.Option("", help="The conditions of the run, in your words; shown on the results page."),
) -> None:
    """Put the result of a Locust run on the Lab's load-test page, next to this project's runner.

    uv run --no-sync python -m locust -f loadtest/locustfile.py --host http://127.0.0.1:8000
    --headless -u 20 -r 5 -t 90s --csv artifacts/ops/locust/run --only-summary"""
    from reco.ops import loadtest as lt
    from reco.ops.labdoc import write_document

    found = lt.locust_summary(csv_prefix, note)
    typer.echo(
        f"Locust: {found['requests']} requests = {found['rps']} rps, errors {found['error_rate']:.1%}, "
        f"p50 {found['overall']['p50_ms']} p95 {found['overall']['p95_ms']} p99 {found['overall']['p99_ms']} ms"
    )
    lt.remember("locust", found)
    runner = lt.remembered("runner") or {}
    typer.echo(str(write_document(lt.lab_document(runner.get("summary"), runner.get("note", ""), found))))


@app.command()
def traffic(
    base_url: str = typer.Option("http://127.0.0.1:8000", help="The API to drive."),
    threads: int = typer.Option(4, min=1, max=64, help="Visitors at a time."),
    seconds: float = typer.Option(120.0, min=1.0, max=7200.0),
    rps: float = typer.Option(8.0, min=0.1, help="Total request rate."),
    journeys_per_visitor: int = typer.Option(
        10, min=1, help="A thread starts over as a new visitor after this many journeys."
    ),
    seed: int = 0,
) -> None:
    """SIMULATED visitors for a recorded run of the MLOps loop: the load test's journeys, sent with a
    user agent the API does not take for a crawler, so the requests are enrolled in experiments,
    canaries and shadows. Every request carries the operator's token (INTERNAL_TOKEN, from the
    environment or .env.local) in X-Reco-Simulated; the gateway labels the visitors it creates for
    them, and every event they cause, as simulated. Without the token nothing is sent."""
    import json

    from reco import config
    from reco.ops import loadtest as lt

    token = config.local_setting("INTERNAL_TOKEN")
    if not token:
        typer.echo(
            "refusing: INTERNAL_TOKEN is not set (environment or .env.local), so the gateway could not "
            "label this traffic as simulated and it would be logged as people.",
            err=True,
        )
        raise typer.Exit(2)
    result = lt.run(
        base_url,
        threads=threads,
        seconds=seconds,
        rps=rps,
        seed=seed,
        user_agent=lt.SIMULATED_AGENT,
        journeys_per_visitor=journeys_per_visitor,
        headers={lt.SIMULATED_HEADER: token},
    )
    summary = lt.summarise(result)
    typer.echo(
        f"SIMULATED traffic: {summary['visitors']} visitors, {summary['requests']} requests in "
        f"{summary['elapsed_s']} s, errors {summary['error_rate']:.1%}, statuses {summary['statuses']}, "
        f"journeys {summary['journeys']}"
    )
    out = config.ARTIFACTS / "ops" / "traffic.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"simulated": True, **summary}, indent=1), encoding="utf-8")
    typer.echo(str(out))
    problems = []
    if summary["cookieless_visitors"]:
        problems.append(
            f"{summary['cookieless_visitors']} of {summary['visitors']} visitors never sent a cookie back, so "
            "the API saw every one of their requests as a new visitor (no history, no click attribution, no "
            "stable canary side). The API marks its cookie Secure under RECO_PROFILE=live; over plain http "
            "run it under the local profile."
        )
    if summary["labelled_visitors"] < summary["visitors"] - threads:  # a thread's last visitor may be cut off
        problems.append(
            f"only {summary['labelled_visitors']} of {summary['visitors']} visitors were answered as "
            "simulated: the gateway did not accept the token (its INTERNAL_TOKEN differs or is empty), and "
            "this traffic was logged as people."
        )
    for problem in problems:
        typer.echo(f"NOT A VALID RUN: {problem}", err=True)
    if problems:
        raise typer.Exit(1)


# ---------------------------------------------------------------------------------------
# the model registry (reco/ops/registry.py)
# ---------------------------------------------------------------------------------------

registry_app = typer.Typer(
    no_args_is_help=True,
    help="Champion and challenger as aliases in the MLflow model registry (docs/mlops.md).",
)
app.add_typer(registry_app, name="registry")


def _deployed_book(profile: str = ""):
    """The policy book as a gateway of this checkout reads it: RECO_PROFILE (environment, then
    .env.local) picks the deployment profile, as it does for the API. Champion and challenger are
    statements about a deployment, so the commands must see the defaults that deployment serves."""
    from reco import config
    from reco.serving.policy import load_policies

    return load_policies(profile=profile or config.local_setting("RECO_PROFILE") or None)


def _deployed_rollouts(book):
    """The rollout plan a gateway of this checkout reads (RECO_ROLLOUT_FILE, else configs/rollout.yaml)."""
    from pathlib import Path

    from reco import config
    from reco.ops.rollout import load_rollouts
    from reco.serving.policy import SURFACES

    defaults = {s: book.default_for(s) for s in SURFACES}
    raw = config.local_setting("RECO_ROLLOUT_FILE")
    path = Path(raw) if raw and Path(raw).is_file() else None
    return defaults, load_rollouts(path=path, policies=set(book.policies), defaults=defaults, strict=False)


def _registry(uri: str):
    from reco.ops import registry as r

    return r.Registry(uri or None)


def _surface(surface: str) -> str:
    from reco.serving.policy import SURFACES

    if surface not in SURFACES:
        raise typer.BadParameter(f"unknown surface {surface}")
    return surface


@registry_app.command("seed")
def registry_seed(
    uri: str = typer.Option("", help="Registry address. Default: the local MLflow store."),
) -> None:
    """Register every surface's default policy and point `champion` at it where none is set.
    Never moves an existing alias."""
    from reco.ops import registry as r

    for row in r.seed_champions(_registry(uri), _deployed_book()):
        typer.echo(
            f"  {row['surface']:22s} {row['policy_id']:16s} version {row['version']:<3d} {row['state']}"
        )


@registry_app.command("status")
def registry_status(
    uri: str = typer.Option("", help="Registry address. Default: the local MLflow store."),
) -> None:
    """Show the aliases and what a gateway started now would do with them. Writes the Lab page."""
    from reco.ops import registry as r
    from reco.ops.labdoc import write_document

    book = _deployed_book()
    defaults, rollouts = _deployed_rollouts(book)
    reg = _registry(uri)
    entries = reg.entries()
    resolution = r.resolve(entries, book, defaults, rollouts)
    for row in resolution.applied:
        typer.echo(
            f"  {row['surface']:22s} {row['alias']:10s} v{row['version']:<3d} {row['policy_id']:16s} "
            f"{row['state']:8s} {row['detail']}"
        )
    if not entries:
        typer.echo("  no aliases are set; run `reco ops registry seed`")
    for problem in resolution.problems:
        typer.echo(f"  problem: {problem}")
    history = {s: reg.versions(s) for s in sorted({e.surface for e in entries})}
    typer.echo(str(write_document(r.lab_document(resolution, defaults, rollouts, history))))


@registry_app.command("challenge")
def registry_challenge(
    surface: str = typer.Option(..., help="The surface."),
    policy: str = typer.Option(..., help="The policy that becomes its challenger."),
    uri: str = typer.Option("", help="Registry address. Default: the local MLflow store."),
    note: str = typer.Option("", help="Why, in a sentence. Stored with the version."),
) -> None:
    """Name a surface's challenger, after the gate: register the policy's current configuration and
    point `challenger` at it. Exit code: 0 pass, 1 fail (no alias is set), 2 incomplete."""
    from reco.ops import registry as r
    from reco.ops.rollout import fixed_order

    surface = _surface(surface)
    book = _deployed_book()
    spec = book.get(policy)
    if spec is None:
        raise typer.BadParameter(f"unknown policy {policy}")
    if book.published is not None and (missing := sorted(set(spec.models) - book.published)):
        typer.echo(f"{policy} uses {', '.join(missing)}, which this deployment profile does not publish.")
        raise typer.Exit(1)
    if fixed_order(surface):
        typer.echo(f"{surface} is a bundle block or a listing: it has no shadow or canary.")
        raise typer.Exit(1)
    reg = _registry(uri)
    champion = next((e for e in reg.entries() if e.surface == surface and e.alias == r.CHAMPION), None)
    champion_policy = champion.policy_id if champion else book.default_for(surface)
    if champion_policy == policy:
        typer.echo(f"{policy} already is the champion of {surface}.")
        raise typer.Exit(1)
    overall = _gate_policy(spec, surface, champion_policy)
    if overall == "fail":
        typer.echo("No alias was set: this policy failed the gate.")
        raise typer.Exit(1)
    version = reg.register(surface, spec, note=note)
    reg.set_alias(surface, r.CHALLENGER, version)
    typer.echo(
        f"{surface}: challenger -> {policy} (version {version}). A running gateway picks it up at its "
        "next start or reload (`reco ops registry reload`); how it is exposed is configs/rollout.yaml."
    )
    raise typer.Exit(EXIT[overall])


@registry_app.command("promote")
def registry_promote(
    surface: str = typer.Option(..., help="The surface whose challenger becomes its champion."),
    uri: str = typer.Option("", help="Registry address. Default: the local MLflow store."),
) -> None:
    """Move `champion` to the challenger's version, after checking the gate again and that the
    registered configuration is the one this code has. Exit code: 0 pass, 1 fail, 2 incomplete."""
    from reco.ops import registry as r

    surface = _surface(surface)
    book = _deployed_book()
    reg = _registry(uri)
    challenger = next((e for e in reg.entries() if e.surface == surface and e.alias == r.CHALLENGER), None)
    if challenger is None:
        typer.echo(f"{surface} has no challenger alias. Name one with `reco ops registry challenge`.")
        raise typer.Exit(2)
    spec = book.get(challenger.policy_id)
    if spec is None or spec.config_hash() != challenger.config_hash:
        typer.echo(
            f"The challenger is version {challenger.version} of {challenger.policy_id}, which is not the "
            "configuration this code has. Nothing was moved; name the challenger again."
        )
        raise typer.Exit(1)
    champion = next((e for e in reg.entries() if e.surface == surface and e.alias == r.CHAMPION), None)
    overall = _gate_policy(spec, surface, champion.policy_id if champion else None)
    if overall == "fail":
        typer.echo("Nothing was moved: the challenger failed the gate.")
        raise typer.Exit(1)
    new, old = reg.promote(surface)
    typer.echo(
        f"{surface}: champion -> {new.policy_id} (version {new.version})"
        + (f", was {old.policy_id} (version {old.version})" if old else "")
        + ". The challenger alias is removed. A running gateway serves it after its next start or reload."
    )
    raise typer.Exit(EXIT[overall])


@registry_app.command("clear")
def registry_clear(
    surface: str = typer.Option(..., help="The surface."),
    alias: str = typer.Option("challenger", help="champion or challenger."),
    uri: str = typer.Option("", help="Registry address. Default: the local MLflow store."),
) -> None:
    """Remove an alias. Without a champion alias the surface's default in configs/policies.yaml serves."""
    _registry(uri).clear_alias(_surface(surface), alias)
    typer.echo(f"{surface}: the alias {alias} is removed.")


@registry_app.command("reload")
def registry_reload(url: str = typer.Option("http://127.0.0.1:8000", help="The gateway.")) -> None:
    """Send the reload signal to a running gateway. Needs INTERNAL_TOKEN in its environment and here."""
    import json

    import httpx

    from reco import config

    token = config.local_setting("INTERNAL_TOKEN")
    if not token:
        typer.echo("INTERNAL_TOKEN is not set (environment or .env.local): the gateway would refuse.")
        raise typer.Exit(2)
    response = httpx.post(
        f"{url.rstrip('/')}/v1/ops/registry/reload", headers={"x-reco-internal": token}, timeout=30
    )
    if response.status_code != 200:
        typer.echo(f"the gateway answered {response.status_code}")
        raise typer.Exit(1)
    body = response.json()
    typer.echo(
        json.dumps(
            {k: body.get(k) for k in ("state", "detail", "defaults", "challengers", "problems")}, indent=1
        )
    )
