"""`reco ope ...` commands."""

from __future__ import annotations

import typer

app = typer.Typer(no_args_is_help=True, help="Off-policy evaluation: estimators checked against known truth.")


@app.command()
def validate(variant: str = "base", k: int = 5, n: int = 20_000, reps: int = 10, seed: int = 0) -> None:
    """Estimators against the simulator's true policy value (simulated data)."""
    from reco.ope.experiments import Bench, recovery_curves
    from reco.sim.report import get_world

    result = recovery_curves(
        get_world(seed), variant=variant, bench=Bench(k=k), sizes=(n,), n_reps=reps, seed=seed
    )
    typer.echo(
        f"SIMULATED DATA, variant {variant}: true value {result['truth']:.4f}, logging policy {result['logging_value']:.4f}"
    )
    for name, rows in result["estimators"].items():
        r = rows[-1]
        typer.echo(
            f"  {name:18s} mean {r['mean']:.4f}  bias {100 * r['rel_bias']:+6.1f}%  z {r['bias_z']:+6.1f}  "
            f"rmse {r['rmse']:.4f}  coverage {r['coverage']:.2f}  ess {r['ess']:.0f}"
        )


@app.command()
def obd(download: bool = False, seed: int = 0) -> None:
    """Run the estimators on the Open Bandit Dataset sample (real logs). --download fetches the 24 MB sample."""
    from reco.data.benchmarks import obd as obd_data
    from reco.ope import obd_experiment

    if download:
        typer.echo(f"sample at {obd_data.download_sample()}")
    result = obd_experiment.run(seed=seed)
    if result["status"] != "ran":
        typer.echo(f"not run: {result['reason']}")
        raise typer.Exit(1)
    for c in result["campaigns"]:
        on = c["on_policy"]
        typer.echo(
            f"{c['campaign']}: on-policy click rate random {on['random']['value']:.4f}, bts {on['bts']['value']:.4f} "
            f"({c['clicks_random']} and {c['clicks_bts']} clicks)"
        )
        for r in c["estimates"]:
            truth = "" if r["truth"] is None else f"  truth {r['truth']:.4f}"
            typer.echo(
                f"  {r['policy'][:44]:44s} {r['estimator']:12s} {r['value']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}] "
                f"ess {r['ess']:.0f}{truth}"
            )


@app.command()
def report(seed: int = 0, reps: int = 30) -> None:
    """Write artifacts/lab/ope.json."""
    from reco.ope.report import build
    from reco.sim.report import get_world

    typer.echo(str(build(get_world(seed), seed=seed, n_reps=reps)))


@app.command("catalog-scale")
def catalog_scale(
    seed: int = 0,
    n: int = typer.Option(10_000, help="rows of one log"),
    reps: int = typer.Option(200, help="sampled logs per design"),
    population: int = typer.Option(2_000, help="simulated shoppers the logs draw from"),
) -> None:
    """SIMULATED. IPS, clipped IPS, SNIPS and marginalised IPS when one item is chosen from the whole
    catalog. Writes artifacts/ope/catalog_scale.json and the section of the Lab's page."""
    from reco.ope import catalog_scale as cs
    from reco.sim.report import get_world

    result = cs.run(
        get_world(seed), setup=cs.Setup(n=n, reps=reps, population=population), seed=seed, log=typer.echo
    )
    typer.echo("SIMULATED DATA")
    for row in [*result["sizes"], result["store_pool"]]:
        e = {name: cs._rmse(v) for name, v in row["estimators"].items() if name != "logged_mean"}
        best = min(e, key=e.get)
        typer.echo(
            f"{row['n_actions']:>6,} actions, pool {row['pool']:>6,}: truth {row['truth']:.4f}, "
            f"IPS rmse {e['ips']:.4f}, lowest {best} {e[best]:.4f}"
        )
    typer.echo(f"wrote {cs.save(result)} in {result['seconds']:.0f} s")
    page = cs.update_lab_document(result)
    typer.echo(
        f"updated {page}" if page else "no Lab page to update; `reco ope report` will include the section"
    )
