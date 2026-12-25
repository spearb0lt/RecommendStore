"""`reco experiments ...` commands: the demonstrations, the config check, and analysis of the event log."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from reco import config

app = typer.Typer(no_args_is_help=True, help="Experiments: bucketing, analysis, interleaving, position bias.")


def _book(strict: bool = True):
    from reco.experiments.config import load_experiments
    from reco.serving.policy import load_policies

    return load_experiments(policies=set(load_policies().policies), strict=strict)


@app.command()
def demo(
    seed: int = typer.Option(None, help="random seed; the default is the published one"),
    scale: float = typer.Option(1.0, help="fraction of the replications to run (1 = the published document)"),
    out: Path = typer.Option(None, help="directory to write experiments.json to (default artifacts/lab)"),
) -> None:
    """Run the demonstrations on SIMULATED traffic and write the Lab document `experiments`."""
    from reco.experiments import demo as demos
    from reco.experiments import labdoc

    results = demos.run_demo(seed=demos.SEED if seed is None else seed, scale=scale)
    path = labdoc.write_document(labdoc.build_document(results), out)
    aa, pk, il, srm, pb = (results[k] for k in ("aa", "peeking", "interleaving", "srm", "position_bias"))
    typer.echo("SIMULATED DATA")
    for name, cell in aa["fpr"].items():
        typer.echo(
            f"A/A false-positive rate, {name:<6} {cell['value']:.4f}  [{cell['ci_low']:.4f}, {cell['ci_high']:.4f}]"
        )
    typer.echo(f"peeking, naive after {pk['looks']} looks      {pk['null']['naive'][-1]['value']:.4f}")
    typer.echo(f"peeking, always-valid               {pk['null']['sequential'][-1]['value']:.4f}")
    typer.echo(f"visitors for 80% power, A/B         {il['n80_ab']}")
    typer.echo(f"visitors for 80% power, interleaved {il['n80_interleaving']}")
    typer.echo(
        f"52/48 flagged at 20,000 visitors    {srm['detect']['0.52'][srm['grid'].index(20_000)]['value']:.4f}"
    )
    typer.echo(f"examination curve, largest error    {pb['max_abs_error']:.4f}")
    learned = next(lg for lg in results["position_model"]["logging"] if lg["key"] == "store")["max_abs_error"]
    typer.echo(f"learned curve, regression-based EM  {learned['by_features']:.4f}")
    typer.echo(f"learned curve, one value per item   {learned['by_item']:.4f}")
    typer.echo(f"wrote {path} in {sum(results['seconds'].values()):.0f} s")


@app.command()
def validate() -> None:
    """Check configs/experiments.yaml against the policies and surfaces, and list what it defines."""
    book = _book(strict=True)
    for exp in book.experiments.values():
        variants = ", ".join(
            f"{v.name}={v.policy} ({share:.0%})"
            for v, share in zip(exp.variants, exp.shares.values(), strict=True)
        )
        typer.echo(f"{exp.id:<28} {exp.status:<8} {exp.kind:<10} {','.join(exp.surfaces):<24} {variants}")
    pb = book.position_bias
    state = (
        f"on, rate {pb.rate:g}, first {pb.top_k} positions, {len(pb.surfaces)} surfaces"
        if pb.enabled
        else "off"
    )
    typer.echo(f"position swap: {state}")


@app.command()
def assign(
    experiment: str = typer.Argument(..., help="experiment id"),
    visitor: str = typer.Option(None, help="a visitor id to look up"),
    n: int = typer.Option(0, help="assign this many synthetic visitor ids and show the split"),
) -> None:
    """Debug assignment: the variant of one visitor, or the split over synthetic ids."""
    from reco.experiments import assignment
    from reco.experiments import stats as st

    exp = _book(strict=False).get(experiment)
    if exp is None:
        raise typer.BadParameter(f"unknown experiment {experiment}")
    if visitor:
        typer.echo(
            f"{visitor}: {assignment.assign(exp, visitor)}  "
            f"(variant bucket {assignment.bucket(visitor, exp.id, exp.salt)}, "
            f"enrol bucket {assignment.bucket(visitor, exp.id, exp.salt, 'enrol')}; status {exp.status})"
        )
    if n > 0:
        got = assignment.assign_many(exp, (f"synthetic{i:010d}" for i in range(n)))
        names = list(exp.expected_shares)
        counts = [got.count(name) for name in names]
        for name, c in zip(names, counts, strict=True):
            typer.echo(f"{name:<16} {c:>10,}  {c / n:.4f}  (expected {exp.expected_shares[name]:.4f})")
        srm = st.srm_check(counts, [exp.expected_shares[name] for name in names])
        typer.echo(f"sample-ratio check: p = {srm.p_value}  mismatch = {srm.mismatch}")


def _num(value: float | None, spec: str) -> str:
    """A number in the given format, or n/a where the analysis has none to give."""
    return "n/a" if value is None else format(value, spec)


def _session():
    from recoapi.db import make_engine, make_session_factory
    from recoapi.settings import get_settings

    engine = make_engine(get_settings().database_url)
    return engine, make_session_factory(engine)


@app.command()
def analyze(
    experiment: str = typer.Argument(..., help="experiment id"),
    simulated: bool = typer.Option(False, help="analyse simulated visitors instead of real ones"),
    as_json: bool = typer.Option(False, "--json", help="print the full result as JSON"),
) -> None:
    """Analyse an experiment from the event log: exposures, sample-ratio check, metric table."""
    from recoapi.services import experiments as service

    exp = _book(strict=False).get(experiment)
    if exp is None:
        raise typer.BadParameter(f"unknown experiment {experiment}")
    engine, factory = _session()
    with factory() as db:
        result = service.analysis_of(db, exp, simulated=simulated)
    engine.dispose()
    if as_json:
        typer.echo(json.dumps(result, indent=1, default=str))
        return
    typer.echo(f"{exp.id} ({exp.kind}, {exp.status}): {result['units']} visitors. {result['caveat']}")
    for row in result["exposures"]:
        share = "n/a" if row["observed_share"] is None else f"{row['observed_share']:.3f}"
        typer.echo(
            f"  {row['variant']:<16} {row['exposures']:>8,}  share {share} (expected {row['expected_share']:.3f})"
        )
    srm = result["srm"]
    typer.echo(
        f"  sample-ratio check: {'MISMATCH' if srm['mismatch'] else srm['note'] or 'ok'} (p = {srm['p_value']})"
    )
    for comp in result["comparisons"]:
        typer.echo(f"  {comp['treatment']} against {comp['control']}:")
        for m in comp["metrics"]:
            if m["diff"] is None:
                typer.echo(f"    {m['metric']:<18} not enough data")
                continue
            # a difference can exist where its interval and p-value do not (one visitor in an arm)
            typer.echo(
                f"    {m['metric']:<18} {_num(m['control'], '.4f')} -> {_num(m['treatment'], '.4f')}  "
                f"diff {_num(m['diff'], '+.4f')} [{_num(m['ci_low'], '+.4f')}, {_num(m['ci_high'], '+.4f')}] "
                f"p = {_num(m['p_value'], '.3f')}; always-valid p = {_num(m['av_p_value'], '.3f')}"
            )
    if result["interleaving"]:
        il = result["interleaving"]
        typer.echo(
            f"  interleaving: {il['wins_a']} prefer {il['a']['variant']}, {il['wins_b']} prefer {il['b']['variant']}, "
            f"{il['ties']} tied; sign test p = {_num(il['p_value'], '.3f')}"
        )


@app.command("position-bias")
def position_bias(
    surface: str = typer.Option(None, help="one surface; the default pools every surface with interventions"),
    out: Path = typer.Option(
        None, help="where to write the curve (default artifacts/experiments/examination.json)"
    ),
) -> None:
    """Estimate the examination curve from the logged swap interventions and save it."""
    from recoapi.services import experiments as service

    book = _book(strict=False)
    engine, factory = _session()
    with factory() as db:
        curve = service.examination(db, book, surface)
    engine.dispose()
    name = f"examination_{surface}.json" if surface else "examination.json"
    path = curve.save(out or config.ARTIFACTS / "experiments" / name)
    typer.echo(f"designated impressions per pair: {curve.n_designated}")
    typer.echo(f"relative examination: {[None if x != x else round(x, 3) for x in curve.relative]}")
    for line in curve.notes:
        typer.echo(f"  note: {line}")
    typer.echo(f"wrote {path}")
