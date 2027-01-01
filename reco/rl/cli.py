"""`reco rl ...` commands. Everything they print or write is SIMULATED DATA, except `benchmark`.

The defaults are the laptop scale (a few minutes on a CPU): the fitted world restricted to its 3,000
most popular items. `--items 0` uses the whole catalog; the sequence models then need a GPU.

    reco rl r1                     off-policy policy gradient over seeds and simulator variants
    reco rl presets                the sequence model with a Q-head under every reward preset
    reco rl ratio                  the conversion preset with the purchase : click ratio swept
    reco rl modes                  SQN against SAC: which of the two lets the reward change the lists
    reco rl r3                     offline RL (behaviour cloning, double DQN, CQL, BCQ) on session logs
    reco rl r4                     a return-conditioned Decision Transformer on the same logs
    reco rl constrained            the most clicks subject to floors, learned from a session log
    reco rl constrained-check      how well that log evaluates the constrained shares
    reco rl benchmark              RetailRocket: SQN and SAC against a tuned GRU4Rec (real data)
    reco rl report                 write the Lab documents `presets` and `rl` from the saved results
    reco rl export-presets         train the presets on the full catalog and save them for serving
"""

from __future__ import annotations

import typer

app = typer.Typer(no_args_is_help=True, help="Reinforcement learning and reward presets (simulated data).")


def _ints(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in text.split(",") if x.strip())


def _variants(text: str) -> tuple[str, ...]:
    from reco.sim.variants import VARIANTS

    if text == "all":
        return tuple(VARIANTS)
    names = tuple(x.strip() for x in text.split(",") if x.strip())
    unknown = [n for n in names if n not in VARIANTS]
    if unknown:
        raise typer.BadParameter(f"unknown simulator variants {unknown}; choose from {sorted(VARIANTS)}")
    return names


def _world(items: int):
    from reco.rl.worlds import describe, rl_world

    world = rl_world(items or None)
    typer.echo(f"SIMULATED DATA: {describe(world)}")
    return world


@app.command()
def r1(
    items: int = 3000,
    variants: str = "all",
    seeds: str = "0,1,2",
    n_log: int = 40_000,
    n_truth: int = 60_000,
    steps: int = 400,
) -> None:
    """R1: IPS, self-normalised, doubly robust and Top-K policy gradients, judged by the true simulator value."""
    from reco.rl import experiments as ex

    study = ex.r1_study(
        _world(items),
        _variants(variants),
        _ints(seeds),
        resume=True,
        n_log=n_log,
        n_truth=n_truth,
        steps=steps,
    )
    base = study["summary"][study["variants"][0]]
    for name, row in base.items():
        cells = "  ".join(f"{key} {v['value']:.4f}" for key, v in row.items())
        typer.echo(f"  {name:10s} {cells}")
    typer.echo(f"saved {ex.RESULTS_DIR / 'r1.json'}")


@app.command()
def presets(
    items: int = 3000,
    variants: str = "all",
    seeds: str = "0,1,2",
    sessions: int = 60_000,
    eval_sessions: int = 20_000,
    epochs: int = 12,
    mode: str = "sac",
    arch: str = "gru4rec",
    floor: float = -1.0,
    device: str = "",
    in_process: bool = False,
) -> None:
    """R2: train every reward preset on the same simulated click log and measure each one."""
    from reco.rl import experiments as ex

    study = ex.r2_study(
        _world(items),
        _variants(variants),
        _ints(seeds),
        n_sessions=sessions,
        n_eval=eval_sessions,
        epochs=epochs,
        mode=mode,
        arch=arch,
        diversity_floor=None if floor < 0 else floor,
        device=device or None,
        isolate=not in_process,
        resume=True,
    )
    base = study["summary"][study["variants"][0]]
    for name, row in base.items():
        if "price" in row:
            typer.echo(
                f"  {name:12s} purchase HR@10 {row['purchase_hr10']['value']:.3f}  coverage {row['coverage']['value']:.3f}  "
                f"price {row['price']['value']:.1f}  sim revenue {row['sim_revenue']['value']:.3f}"
            )
    typer.echo(f"saved {ex.RESULTS_DIR / 'r2_presets.json'}")


@app.command()
def ratio(
    items: int = 3000, seeds: str = "0,1,2", sessions: int = 60_000, epochs: int = 12, device: str = ""
) -> None:
    """R2: the conversion preset with the purchase : click reward ratio swept."""
    from reco.rl import experiments as ex

    ex.r2_ratio_sweep(
        _world(items), _ints(seeds), resume=True, n_sessions=sessions, epochs=epochs, device=device or None
    )
    typer.echo(f"saved {ex.RESULTS_DIR / 'r2_ratio.json'}")


@app.command()
def modes(
    items: int = 3000, seeds: str = "0,1,2", sessions: int = 60_000, epochs: int = 12, device: str = ""
) -> None:
    """R2: the same presets as SQN (Q-loss as a regulariser) and as SAC (Q-weighted supervised loss)."""
    from reco.rl import experiments as ex

    ex.r2_modes(
        _world(items), _ints(seeds), resume=True, n_sessions=sessions, epochs=epochs, device=device or None
    )
    typer.echo(f"saved {ex.RESULTS_DIR / 'r2_modes.json'}")


@app.command()
def r3(
    items: int = 3000,
    variants: str = "base,noisy_taste,drift",
    seeds: str = "0,1,2",
    logging: str = "broad",
    episodes: int = 10_000,
    steps: int = 2000,
    name: str = "",
) -> None:
    """R3: offline RL on one-slot session logs with the quit mechanism. --logging broad or narrow.

    The default variants are the ones that differ from the base for a one-slot click policy; the
    others change how a slate is examined or how price acts on purchases."""
    from reco.rl import experiments as ex

    study = ex.r3_study(
        _world(items),
        _variants(variants),
        _ints(seeds),
        logging=logging,
        n_episodes=episodes,
        n_truth=episodes,
        steps=steps,
        name=name or None,
        resume=True,
    )
    base = study["summary"][study["variants"][0]]
    for policy, row in base.items():
        typer.echo(f"  {policy:10s} true return {row['true']['value']:.4f}")
    typer.echo(f"saved {ex.RESULTS_DIR / (study['name'] + '.json')}")


@app.command()
def r4(
    items: int = 3000,
    variants: str = "base,noisy_taste,drift",
    seeds: str = "0,1,2",
    logging: str = "broad",
    episodes: int = 10_000,
    steps: int = 2000,
    dt_steps: int = 2000,
    device: str = "cpu",
    name: str = "",
) -> None:
    """R4: a return-conditioned Decision Transformer on the session logs of R3. SIMULATED DATA.

    Same environment, logging policy and seeds as `reco rl r3`, so the two tables can be read side
    by side. Needs PyTorch."""
    from reco.rl import experiments as ex

    study = ex.r4_study(
        _world(items),
        _variants(variants),
        _ints(seeds),
        logging=logging,
        n_episodes=episodes,
        n_truth=episodes,
        steps=steps,
        dt_steps=dt_steps,
        device=device,
        name=name or None,
        resume=True,
    )
    base = study["summary"][study["variants"][0]]
    for policy, row in base.items():
        asked = f"  asked {row['asked']['value']:.2f}" if "asked" in row else ""
        typer.echo(f"  {policy:14s} true return {row['true']['value']:.4f}{asked}")
    typer.echo(f"saved {ex.RESULTS_DIR / (study['name'] + '.json')}")


@app.command()
def merge(name: str, parts: str, items: int = 3000) -> None:
    """Join studies run as separate processes (for example one per seed): --parts r3_broad_s0,r3_broad_s1."""
    from reco.rl import experiments as ex

    ex.merge_studies(name, [p.strip() for p in parts.split(",") if p.strip()], _world(items))
    typer.echo(f"saved {ex.RESULTS_DIR / (name + '.json')}")


@app.command()
def benchmark(
    max_sequences: int = 0,
    epochs: int = 20,
    seeds: str = "0",
    device: str = "",
    in_process: bool = False,
) -> None:
    """RetailRocket (REAL data): GRU, GRU-SQN, GRU-SAC and a tuned GRU4Rec under the protocol of Xin et al.

    --max-sequences N runs on a random sample of N visitor sequences (a reduced run; its numbers are
    not comparable with the paper's). 0 uses all 195 thousand, which needs a GPU.
    """
    from reco.rl import benchmark as bm

    if not bm.available():
        typer.echo(
            "data/benchmarks/retailrocket/events.parquet is missing; run `reco data bench-retailrocket`"
        )
        raise typer.Exit(1)
    result = bm.run(
        max_sequences or None,
        epochs=epochs,
        seeds=_ints(seeds),
        device=device or None,
        isolate=not in_process,
    )
    typer.echo(f"REAL DATA ({'full' if result['full_scale'] else 'reduced'} scale): {result['data']['used']}")
    for name, row in result["summary"].items():
        typer.echo(
            f"  {name:8s} purchase HR@10 {row['purchase_hr10']['value']:.4f} NDCG@10 {row['purchase_ndcg10']['value']:.4f}  "
            f"click HR@10 {row['click_hr10']['value']:.4f} NDCG@10 {row['click_ndcg10']['value']:.4f}"
        )


@app.command()
def constrained(
    items: int = 3000,
    seeds: str = "0,1,2",
    tail: float = 0.40,
    new_category: float = 0.65,
    rounds: int = 20,
    bound: float = 0.5,
    eta: float = 1.0,
    episodes: int = 20_000,
    steps: int = 2000,
    arms: str = "fqe,corrected,simulator",
    features: str = "context",
) -> None:
    """Constrained policy learning from a session log: the most clicks subject to floors on the share
    of long-tail items and of categories new to the session (Le, Voloshin, Yue 2019). SIMULATED DATA.

    A floor of 0 leaves that constraint out. Results go to artifacts/rl/constrained.json and into the
    Lab's reinforcement-learning page."""
    from reco.rl import constrained as crl
    from reco.rl import experiments as ex

    floors = [("tail", tail), ("new_category", new_category)]
    cons = tuple(crl.Constraint(name, floor) for name, floor in floors if floor > 0)
    if not cons:
        typer.echo("set at least one floor above 0")
        raise typer.Exit(1)
    study = crl.study(
        _world(items),
        _ints(seeds),
        constraints=cons,
        game=crl.GameConfig(bound=bound, eta=eta, rounds=rounds),
        resume=True,
        log=ex.log,
        n_episodes=episodes,
        steps=steps,
        arms=tuple(a.strip() for a in arms.split(",") if a.strip()),
        features=features,
    )
    typer.echo("SIMULATED DATA")
    for key, label in crl.POLICY_ROWS:
        row = study["summary"].get(key)
        if row:
            shares = "  ".join(
                f"{c.signal} {s['value']:.3f}" for c, s in zip(cons, row["shares"], strict=True)
            )
            typer.echo(
                f"  {label:34s} clicks {row['objective']['value']:.4f}  {shares}  "
                f"floors met in {row['feasible']} of {row['n_seeds']}, "
                f"largest shortfall {100.0 * row['shortfall']['max']:.1f} points"
            )
    typer.echo(f"saved {ex.RESULTS_DIR / (crl.RESULT_NAME + '.json')}")
    path = crl.update_lab_document(study)
    if path:
        typer.echo(f"updated {path}")


@app.command("constrained-check")
def constrained_check(items: int = 3000, seed: int = 0, episodes: int = 20_000, steps: int = 2000) -> None:
    """How far the log's evaluation of the constrained shares is from the simulator, for policies
    paid increasing amounts for them, with and without the context features. SIMULATED DATA."""
    from reco.rl import constrained as crl
    from reco.rl import experiments as ex

    check = crl.evaluation_check(_world(items), seed=seed, n_episodes=episodes, steps=steps, log=ex.log)
    typer.echo("SIMULATED DATA")
    for fs, block in check["feature_sets"].items():
        for row in block["rows"]:
            err = [e - t for e, t in zip(row["estimate"]["shares"], row["true"]["shares"], strict=True)]
            typer.echo(
                f"  {fs:8s} {row['policy']:14s} {row['multipliers'] or ''!s:16} "
                f"estimated minus true share: {'  '.join(f'{x * 100:+.1f}' for x in err)} points"
            )
    typer.echo(f"saved {ex.RESULTS_DIR / (crl.CHECK_NAME + '.json')}")
    study = crl.load()
    if study and study.get("summary") and crl.update_lab_document(study):
        typer.echo("updated the Lab page")


@app.command()
def report(only: str = "presets,rl") -> None:
    """Write artifacts/lab/presets.json and artifacts/lab/rl.json from the saved results."""
    from reco.rl import report as rp

    for kind in (k.strip() for k in only.split(",") if k.strip()):
        path = rp.BUILDERS[kind]()
        typer.echo(str(path) if path else f"{kind}: no results yet; run the experiments first")


@app.command("export-presets")
def export_presets(
    items: int = 0,
    sessions: int = 400_000,
    epochs: int = 12,
    mode: str = "sac",
    arch: str = "gru4rec",
    floor: float = -1.0,
    device: str = "",
    seed: int = 0,
) -> None:
    """Train the presets on simulated logs of the whole catalog and save them under
    artifacts/models/rl_<preset> for the policy registry. The models are trained on SIMULATED data
    and are labelled so in their metadata. Needs a GPU at the full catalog size."""
    from reco import config
    from reco.rl import experiments as ex

    world = _world(items)
    if world.meta.get("subset_of_items"):
        typer.echo("a restricted world has its own item numbering and cannot be served; use --items 0")
        raise typer.Exit(1)
    cell = ex.r2_run(
        world,
        "base",
        seed,
        n_sessions=sessions,
        epochs=epochs,
        mode=mode,
        arch=arch,
        diversity_floor=None if floor < 0 else floor,
        device=device or None,
        keep_models=True,
    )
    for name, model in cell["_models"].items():
        model.meta.update(
            simulated=True,
            trained_on="simulated click sessions (reco.sim), base variant",
            reward_preset=name,
            dataset_version=world.meta.get("dataset_version", ""),
        )
        out = config.ARTIFACTS / "models" / f"rl_{name}"
        model.save(out)
        typer.echo(f"saved {out} (SIMULATED training data)")
