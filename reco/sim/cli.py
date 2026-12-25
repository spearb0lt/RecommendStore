"""`reco sim ...` commands. Everything they print or write is simulated data."""

from __future__ import annotations

import typer

app = typer.Typer(no_args_is_help=True, help="The shopper simulator (simulated data).")


@app.command("fit-world")
def fit_world(seed: int = 0, refit: bool = False) -> None:
    """Fit the simulated world on the processed dataset and cache it under artifacts/sim/."""
    from reco.sim.world import load_or_fit_world

    world = load_or_fit_world(seed, refit=refit)
    typer.echo(
        f"SIMULATED world: {world.n_items} items, {len(world.hist_items)} histories, meta {world.meta}"
    )


@app.command()
def value(variant: str = "base", n: int = 100_000, k: int = 5, pool: int = 20, seed: int = 0) -> None:
    """True value (clicks per slate) of the built-in policies in one simulator variant."""
    from reco.sim.logs import policy_value
    from reco.sim.report import builtin_policies, get_world
    from reco.sim.variants import make_env

    world = get_world(seed)
    env = make_env(world, variant, n_users=5000, slate_size=k, n_candidates=pool)
    typer.echo(f"SIMULATED DATA, variant {variant}")
    for name, policy in builtin_policies(world, k).items():
        mean, se = policy_value(env, policy, n, seed=seed)
        typer.echo(f"  {name:10s} {mean:.4f} +/- {1.96 * se:.4f}")


@app.command()
def log(
    policy: str = "popular",
    variant: str = "base",
    n: int = 10_000,
    k: int = 5,
    pool: int = 20,
    seed: int = 0,
    events: int = 0,
) -> None:
    """Generate a simulated log with exact propensities under artifacts/sim/logs/ (never committed).

    With --events N also writes the first N requests as JSON lines in the production event schema.
    """
    import json

    import numpy as np

    from reco import config
    from reco.sim.logs import collect_log, to_events
    from reco.sim.report import builtin_policies, get_world
    from reco.sim.variants import make_env

    world = get_world(seed)
    env = make_env(world, variant, n_users=min(5000, n), slate_size=k, n_candidates=pool)
    lg = collect_log(env, builtin_policies(world, k)[policy], n, seed=seed)
    out = config.ARTIFACTS / "sim" / "logs"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{policy}_{variant}_k{k}_n{n}_seed{seed}"
    np.savez_compressed(
        out / f"{stem}.npz",
        candidates=lg.candidates,
        history=lg.history,
        scores=lg.scores,
        order=lg.order,
        items=lg.items,
        propensity=lg.propensity,
        click=lg.click,
        cart=lg.cart,
        purchase=lg.purchase,
        revenue=lg.revenue,
        simulated=np.array(True),
    )
    typer.echo(f"SIMULATED log: {out / (stem + '.npz')} ({n} requests, {int(lg.click.sum())} clicks)")
    if events:
        impressions, outcomes = to_events(
            lg, world.item_price, dataset_version=str(world.meta.get("dataset_version", "")), limit=events
        )
        with (out / f"{stem}.impressions.jsonl").open("w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(row) + "\n" for row in impressions)
        with (out / f"{stem}.outcomes.jsonl").open("w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(row) + "\n" for row in outcomes)
        typer.echo(f"  {len(impressions)} impressions and {len(outcomes)} outcomes, all flagged is_simulated")


@app.command()
def report(only: str = "simulator") -> None:
    """Write Lab documents: simulator (default), or a comma-separated list of simulator,ope,bandits."""
    from reco.sim.report import main

    main(["--only", only])
