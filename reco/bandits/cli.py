"""`reco bandits ...` commands. Regret is measured in the simulator (simulated data)."""

from __future__ import annotations

import typer

app = typer.Typer(no_args_is_help=True, help="Bandits B1 to B5: regret in the simulator (simulated data).")


@app.command()
def regret(which: str = "b4", seeds: int = 5, seed: int = 0) -> None:
    """Final regret of one experiment: b1 (fixed arms), b2 (linear, includes B3), b4 (policy selection), b5 (bundle discount)."""
    from reco.bandits import experiments as ex
    from reco.sim.report import get_world

    world = get_world(seed)
    runs = {
        "b1": lambda: ex.arm_regret(world, n_seeds=seeds, seed=seed),
        "b2": lambda: ex.contextual_regret(world, n_seeds=seeds, seed=seed),
        "b4": lambda: ex.policy_selection_regret(world, n_seeds=seeds, seed=seed),
        "b5": lambda: ex.bundle_regret(world, n_seeds=seeds, seed=seed),
    }
    if which not in runs:
        raise typer.BadParameter(f"choose one of {sorted(runs)}")
    result = runs[which]()
    typer.echo(f"SIMULATED DATA, {which}: {result['requests']} requests, {result['n_seeds']} seeds")
    for name, f in result["final"].items():
        typer.echo(f"  {name:36s} regret {f['regret']:10.1f} [{f['regret_lo']:.1f}, {f['regret_hi']:.1f}]")


@app.command()
def report(seed: int = 0, seeds: int = 10) -> None:
    """Write artifacts/lab/bandits.json."""
    from reco.bandits.report import build
    from reco.sim.report import get_world

    typer.echo(str(build(get_world(seed), seed=seed, n_seeds=seeds)))
