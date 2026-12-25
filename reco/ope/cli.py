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
