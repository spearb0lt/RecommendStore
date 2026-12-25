"""`reco rank multitask ...` commands: the multi-task ranker (model 19). Importing this module does
not import torch.

    prepare --source rees46|sim     build the training table (benchmark events, or simulated logs)
    train   --source rees46|sim     fit the model and its baselines, export ONNX, save predictions
    report                          metrics with bootstrap intervals and the Lab document
    score                           stage probabilities for a few rows, through the served scorer
    publish                         copy the store model to artifacts/models so a policy can rank with it
"""

from __future__ import annotations

import typer

app = typer.Typer(no_args_is_help=True, help="Multi-task ranker: click, cart and purchase heads.")


def _params() -> dict:
    """Settings from configs/models/multitask.yaml (empty when the file is absent: built-in defaults)."""
    import yaml

    from reco import config

    path = config.CONFIGS / "models" / "multitask.yaml"
    if not path.is_file():
        return {}
    return dict((yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("params") or {})


def _dir(source: str, benchmark: str = ""):
    from reco.rank.multitask_data import data_dir

    if source not in ("rees46", "sim"):
        raise typer.BadParameter("source must be rees46 or sim")
    return data_dir("sim" if source == "sim" else (benchmark or "rees46_electronics"))


@app.command()
def prepare(
    source: str = typer.Option(..., help="rees46 (benchmark, real events) or sim (store, SIMULATED logs)."),
    benchmark: str = typer.Option(
        "", help="Directory under data/benchmarks/ for --source rees46. Default: rees46_electronics."
    ),
    user_sample_pct: int = typer.Option(100, help="rees46: hash sample of users to keep, in percent."),
    requests: int = typer.Option(200_000, help="sim: simulated requests; each gives `slate` rows."),
    slate: int = typer.Option(5, help="sim: items shown per request."),
    pool: int = typer.Option(20, help="sim: candidates per request."),
    variant: str = typer.Option("base", help="sim: simulator variant (see reco.sim.variants)."),
    seed: int = 0,
) -> None:
    """Build the training table under artifacts/multitask/<source>/ (never committed)."""
    import json

    out = _dir(source, benchmark)
    if source == "sim":
        from reco.rank.multitask_sim import prepare_sim

        data, _ = prepare_sim(
            n_requests=requests, slate=slate, pool=pool, variant=variant, seed=seed, out_dir=out
        )
        typer.echo("SIMULATED DATA: every label below was drawn from the simulator.")
    else:
        from reco.rank.multitask_data import prepare_rees46

        name = benchmark or "rees46_electronics"
        data = prepare_rees46(name=name, user_sample_pct=user_sample_pct, out_dir=out)
        typer.echo("REES46 has no impressions: the funnel is view -> cart -> purchase, with no click stage.")
    typer.echo(json.dumps(data.summary(), indent=1))
    typer.echo(f"wrote {out}")


@app.command()
def train(
    source: str = typer.Option(..., help="rees46 or sim."),
    benchmark: str = "",
    epochs: int = typer.Option(0, help="Upper limit; early stopping on validation decides. 0 = config."),
    batch_size: int = typer.Option(0, help="0 = the value in configs/models/multitask.yaml."),
    lr: float = typer.Option(0.0, help="0 = the value in configs/models/multitask.yaml."),
    patience: int = typer.Option(0, help="0 = the value in configs/models/multitask.yaml."),
    device: str = typer.Option("", help="cuda or cpu. Default: cuda when available."),
    threads: int = typer.Option(4, help="CPU threads for torch."),
    seed: int = 0,
    resume: bool = typer.Option(True, help="Reuse finished fits of an interrupted run on the same table."),
    extra_seeds: int = typer.Option(0, help="Repeat the chained variants with this many other seeds."),
) -> None:
    """Fit on TRAIN, stop on VAL, refit on TRAIN + VAL, score TEST once, export ONNX, save predictions.

    The evaluation is a separate command (`report`) and a separate process on purpose: it fits the
    LightGBM baseline, and LightGBM and PyTorch each bring their own OpenMP runtime, which do not
    reliably share one Windows process.
    """
    from dataclasses import replace

    from reco.rank.multitask import StoreItems
    from reco.rank.multitask_data import FunnelData
    from reco.train import multitask as T  # the only torch import of this module

    out = _dir(source, benchmark)
    data = FunnelData.load(out)
    if data.spec.simulated:
        typer.echo("SIMULATED DATA: this model is trained on simulated logs and is labelled as such.")
    items = StoreItems.load(out / "items.npz") if (out / "items.npz").is_file() else None
    params = _params()
    given = {"epochs": epochs, "batch_size": batch_size, "lr": lr, "patience": patience}
    net_keys = ("emb_dim", "cross_layers", "n_experts", "expert_dims", "tower_dims", "dropout")
    net_cfg = T.NetConfig(
        **{k: tuple(v) if isinstance(v, list) else v for k, v in params.items() if k in net_keys}
    )
    cfg = T.TrainConfig(
        **{k: v for k, v in params.items() if k in ("epochs", "batch_size", "lr", "weight_decay", "patience")}
    )
    cfg = replace(
        cfg, device=device or None, threads=threads, seed=seed, **{k: v for k, v in given.items() if v}
    )
    summary = T.train_all(data, net_cfg, cfg, out_dir=out, items=items, resume=resume)
    if extra_seeds > 0:
        more = tuple(seed + 1 + i for i in range(extra_seeds))
        T.seed_study(data, more, net_cfg, cfg, out_dir=out, resume=resume)
    (out / "predictions_lightgbm.npz").unlink(missing_ok=True)  # the tree baseline is refitted by `report`
    typer.echo(f"model: {out / 'model'} (ONNX parity {summary['export'].get('parity_max_abs_diff')})")
    typer.echo("next: `reco rank multitask report` fits the LightGBM baseline and writes the Lab document")


@app.command()
def report(
    source: str = typer.Option("", help="rees46, sim, or empty for every source that has predictions."),
    benchmark: str = "",
    boot: int = typer.Option(300, help="Bootstrap resamples for the intervals."),
    threads: int = typer.Option(4, help="CPU threads for LightGBM."),
    seed: int = 0,
) -> None:
    """Fit the LightGBM baseline (once per table), compute the metrics of every model from the saved
    predictions, and rewrite artifacts/lab/multitask.json. Does not import torch."""
    from reco.rank.multitask_data import data_dir
    from reco.rank.multitask_report import run_source, write_lab_doc

    root = data_dir("x").parent
    names = (
        [_dir(source, benchmark).name] if source else sorted(p.parent.name for p in root.glob("*/data.npz"))
    )
    for name in names:
        if (root / name / "predictions_torch.npz").is_file():
            _echo(run_source(name, n_boot=boot, seed=seed, threads=threads))
    typer.echo(f"lab document: {write_lab_doc()}")


@app.command()
def score(
    source: str = typer.Option("sim", help="rees46 or sim."), benchmark: str = "", rows: int = 5
) -> None:
    """Score the first test rows through the served scorer (ONNX Runtime, no torch)."""
    import numpy as np

    from reco.rank.multitask import MultiTaskScorer
    from reco.rank.multitask_data import TEST, FunnelData

    out = _dir(source, benchmark)
    scorer = MultiTaskScorer.load(out / "model")
    data = FunnelData.load(out)
    take = data.rows(TEST)[:rows]
    if scorer.simulated:
        typer.echo("SIMULATED DATA: this model was trained on simulated logs.")
    typer.echo("stages: " + ", ".join(scorer.tasks))
    for p, y in zip(scorer.predict(data.x[take]), data.y[take], strict=True):
        typer.echo(f"  predicted {np.round(p, 5).tolist()}  observed {y.tolist()}")


@app.command()
def publish(
    name: str = typer.Option("multitask", help="Model name under artifacts/models; policies refer to it."),
    objective: str = typer.Option("purchase", help="The funnel stage whose probability orders the list."),
    history_len: int = typer.Option(
        0, help="History width the model was trained with. 0 = the simulated world's default."
    ),
) -> None:
    """Copy the store model (trained on SIMULATED logs) to artifacts/models so a policy can use it as
    its ranker. Refuses a model whose catalog is not the current one."""
    import json

    from reco import config
    from reco.rank.multitask import MultiTaskScorer
    from reco.rank.multitask_ranker import SIM_HISTORY_LEN, MultiTaskRanker

    scorer = MultiTaskScorer.load(_dir("sim") / "model")
    manifest = config.PROCESSED / "manifest.json"
    if manifest.is_file():
        current = json.loads(manifest.read_text(encoding="utf-8")).get("dataset_version")
        trained = (scorer.spec.meta.get("world") or {}).get("dataset_version")
        if trained != current:
            raise typer.BadParameter(
                f"the model was trained in a world of dataset version {trained}; the catalog is {current}. "
                "Run `reco rank multitask prepare --source sim` and `train` again."
            )
    ranker = MultiTaskRanker.from_scorer(
        scorer, objective=objective, history_len=history_len or SIM_HISTORY_LEN
    )
    out = config.ARTIFACTS / "models" / name
    ranker.save(out)
    typer.echo("SIMULATED DATA: this ranker was trained on simulated logs; policies using it say so.")
    typer.echo(f"published {out} (ranks by p({objective}), {ranker.n_items:,} items)")


def _echo(result: dict) -> None:
    from reco.rank.multitask_report import LABELS

    tag = "SIMULATED " if result["simulated"] else ""
    for task in result["tasks"]:
        stage = result["stages"][task]
        typer.echo(
            f"{tag}{result['source']} / {task}: {stage['positives']:,} positives in {result['test_rows']:,}"
        )
        for name, m in stage["models"].items():
            typer.echo(
                f"  {LABELS.get(name, name):42s} auc {m['auc']['value']:.4f} "
                f"[{m['auc']['ci_low']:.4f}, {m['auc']['ci_high']:.4f}]  "
                f"logloss {m['log_loss']['value']:.5f}  rel {m['rel_log_loss']['value']:.4f}  "
                f"ece/base {m['rel_ece']['value']:.3f}  {m.get('vs_multitask', '')}"
            )


if __name__ == "__main__":
    app()
