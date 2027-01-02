"""R2 benchmark on RetailRocket: SQN and SAC against a tuned GRU4Rec. REAL DATA, not simulated.

The protocol is the one of Xin et al. (SIGIR 2020, arXiv 2006.05779), read from the paper and the
released preprocessing code (`preprocess_kaggle.py`, `split_data.py`, `replay_buffer.py`) on
2026-12-25:

- views are clicks, add-to-carts are purchases, `transaction` rows are dropped;
- a sequence is everything one visitor did, in time order (the paper calls it a session);
- sequences with two events or fewer are removed, then items with two interactions or fewer, in one
  pass (the paper words the two filters the other way round; the code order is used here);
- the sequences are split at random 8 : 1 : 1 into train, validation and test;
- the state is the last 10 items; every event is scored, the first one from an all-padding state;
- ranking is over all items, nothing is excluded; hit rate and NDCG at 5, 10, 20 are reported
  separately for clicks and for purchases;
- rewards: 0.2 per click and 1.0 per purchase (the code's defaults; the paper states the ratio 5),
  discount 0.5.

What is compared, each with the same small grid tuned on the validation split by NDCG@10 over all
events (early stopping with patience 2 on the same number), and the chosen model scored on the test
split once:

    GRU           the supervised GRU of the paper (separate output layer)
    GRU-SQN       the same with the Q-head and L_s + L_q
    GRU-SAC       the same with the Q-weighted supervised loss after a warm-up of four epochs (the
                  released code warms up for 15,000 steps, about four epochs of the full data)
    GRU4Rec       this project's GRU4Rec (`reco.train.sequential`: tied item embeddings, full softmax
                  cross-entropy). It is not the official GRU4Rec implementation, which Rajapakse and
                  Jannach (SIGIR 2025, doi 10.1145/3726302.3730322) used.

Deviations from the paper: no refit on train plus validation (the paper has none either); results are
from one seed unless more are passed (the paper averages five runs); and when `max_sequences` is set
the run is a random sample of the filtered sequences with the catalog restricted to the items in it,
which is not the paper's dataset and whose numbers must not be set beside the paper's.

Licence: RetailRocket is CC BY-NC-SA 4.0. Nothing derived from it is written outside `artifacts/`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from reco import config
from reco.rl.sessions import InteractionLog

NAME = "retailrocket"
STATE_LEN = 10
R_CLICK, R_PURCHASE, GAMMA = 0.2, 1.0, 0.5
# Xin et al. 2020, Table 1 (RetailRocket after their filters)
PAPER_TABLE1 = {"sequences": 195_523, "items": 70_852, "clicks": 1_176_680, "purchases": 57_269}
# Xin et al. 2020, Table 3 (RetailRocket), GRU backbone, top 10
PAPER_TABLE3 = {
    "GRU": {"purchase_hr10": 0.5107, "purchase_ndcg10": 0.3995, "click_hr10": 0.2673, "click_ndcg10": 0.1878},
    "GRU-SQN": {
        "purchase_hr10": 0.5589,
        "purchase_ndcg10": 0.4289,
        "click_hr10": 0.2967,
        "click_ndcg10": 0.2094,
    },
    "GRU-SAC": {
        "purchase_hr10": 0.5464,
        "purchase_ndcg10": 0.4341,
        "click_hr10": 0.2930,
        "click_ndcg10": 0.2074,
    },
}
# Rajapakse and Jannach 2025, online material (https://dilina-r.github.io/rl-rec), SQN protocol, hit rate at 20
REASSESSMENT_HR20 = {
    "clicks": {"GRU4Rec": 0.480, "GRU-SQN": 0.271},
    "purchases": {"GRU4Rec": 0.824, "GRU-SQN": 0.331},
}
MODELS: dict[str, dict[str, Any]] = {
    "GRU": {"mode": "supervised", "head": "dense"},
    "GRU-SQN": {"mode": "sqn", "head": "dense"},
    "GRU-SAC": {"mode": "sac", "head": "dense", "normalize_weights": False},
    "GRU4Rec": {"mode": "supervised", "head": "tied"},
}
GRID: tuple[dict[str, Any], ...] = (
    {"d": 64, "hidden": 64, "lr": 5e-3, "dropout": 0.1},
    {"d": 64, "hidden": 64, "lr": 1e-3, "dropout": 0.1},
    {"d": 128, "hidden": 128, "lr": 1e-3, "dropout": 0.2},
    {"d": 128, "hidden": 256, "lr": 1e-3, "dropout": 0.3},
)
SAC_WARMUP_EPOCHS = 4


def available(path: Path | None = None) -> bool:
    return Path(path or config.DATA / "benchmarks" / NAME / "events.parquet").is_file()


def load(
    path: Path | None = None, max_sequences: int | None = None, seed: int = 0
) -> tuple[InteractionLog, dict[str, Any]]:
    """RetailRocket as logged interactions under the protocol above, and the counts at each step."""
    import duckdb

    path = Path(path or config.DATA / "benchmarks" / NAME / "events.parquet")
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run `reco data bench-retailrocket` first")
    con = duckdb.connect()
    try:
        user, item, buy = (
            con.execute(
                f"""
            SELECT user_id, item_id, (event = 'cart') AS buy
            FROM read_parquet('{path.as_posix()}')
            WHERE event IN ('view', 'cart')
            ORDER BY user_id, ts, buy
            """
            )
            .fetchnumpy()
            .values()
        )
    finally:
        con.close()
    user, item, buy = np.asarray(user), np.asarray(item), np.asarray(buy, dtype=bool)
    stats: dict[str, Any] = {"events_read": len(user), "simulated": False}

    _, seq, length = np.unique(user, return_inverse=True, return_counts=True)
    keep = length[seq] > 2  # sequences with two events or fewer are removed first
    user, item, buy = user[keep], item[keep], buy[keep]
    _, item_idx, item_count = np.unique(item, return_inverse=True, return_counts=True)
    keep = item_count[item_idx] > 2  # then items with two interactions or fewer
    user, item, buy = user[keep], item[keep], buy[keep]
    _, seq = np.unique(user, return_inverse=True)
    stats["filtered"] = {
        "sequences": int(seq.max()) + 1,
        "items": len(np.unique(item)),
        "clicks": int((~buy).sum()),
        "purchases": int(buy.sum()),
    }
    stats["paper_table1"] = PAPER_TABLE1
    stats["matches_paper_table1"] = stats["filtered"] == PAPER_TABLE1

    if max_sequences is not None and max_sequences < stats["filtered"]["sequences"]:
        chosen = np.random.default_rng(seed).choice(
            stats["filtered"]["sequences"], max_sequences, replace=False
        )
        mask = np.zeros(stats["filtered"]["sequences"], dtype=bool)
        mask[chosen] = True
        keep = mask[seq]
        item, buy = item[keep], buy[keep]
        _, seq = np.unique(seq[keep], return_inverse=True)
        stats["sampled"] = True
    else:
        stats["sampled"] = False
    _, item = np.unique(item, return_inverse=True)
    n = len(item)
    start = np.ones(n, dtype=bool)
    start[1:] = seq[1:] != seq[:-1]
    first_row = np.maximum.accumulate(np.where(start, np.arange(n), 0))
    pos = np.arange(n) - first_row
    state = np.full((n, STATE_LEN), -1, dtype=np.int32)
    for back in range(1, STATE_LEN + 1):
        ok = pos >= back
        state[ok, STATE_LEN - back] = item[np.flatnonzero(ok) - back]
    last = np.ones(n, dtype=bool)
    last[:-1] = seq[1:] != seq[:-1]
    stats["used"] = {
        "sequences": int(seq.max()) + 1,
        "items": int(item.max()) + 1,
        "clicks": int((~buy).sum()),
        "purchases": int(buy.sum()),
    }
    log = InteractionLog(
        state=state,
        item=item.astype(np.int32),
        cart=buy,
        purchase=buy,
        session=seq.astype(np.int64),
        last=last,
        n_sessions=stats["used"]["sequences"],
        n_requests=0,
        meta={"dataset": NAME, "simulated": False, "licence": "CC BY-NC-SA 4.0"},
        simulated=False,
    )
    return log, stats


def _row(metrics: dict[str, dict[str, float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for kind in ("purchase", "click"):
        for k in (5, 10, 20):
            out[f"{kind}_hr{k}"] = metrics[kind][f"hr@{k}"]
            out[f"{kind}_ndcg{k}"] = metrics[kind][f"ndcg@{k}"]
    return out


def run(
    max_sequences: int | None = None,
    epochs: int = 20,
    grid: tuple[dict[str, Any], ...] = GRID,
    models: tuple[str, ...] = tuple(MODELS),
    seeds: tuple[int, ...] = (0,),
    isolate: bool = True,
    device: str | None = None,
    out_dir: Path | None = None,
    path: Path | None = None,
    save: bool = True,
    verbose: bool = False,
    label: str = "retailrocket",
) -> dict[str, Any]:
    """Tune every model on validation with the same grid, score the chosen one on test, save the result.

    `label` only names the data in the progress lines, so a self-test on a synthetic log is not
    printed as RetailRocket."""
    from reco.rl import jobs
    from reco.rl import preset_eval as pe
    from reco.rl.experiments import RESULTS_DIR, load_result, save_result, t_interval
    from reco.rl.experiments import log as say

    full, stats = load(path, max_sequences, seed=0)
    n_items = stats["used"]["items"]
    # A finished seed is kept and read back by a later run with the same data and settings: the
    # full run is hours a seed, and a run that stops must not start from nothing.
    checkpoint = Path(out_dir or RESULTS_DIR) / "cells" if save else None
    settings = json.loads(
        json.dumps(
            {
                "used": stats["used"],
                "sampled": bool(stats["sampled"]),
                "epochs": epochs,
                "grid": list(grid),
                "models": {name: MODELS[name] for name in models},
                "state_len": STATE_LEN,
                "gamma": GAMMA,
                "rewards": [R_CLICK, R_PURCHASE],
                "sac_warmup_epochs": SAC_WARMUP_EPOCHS,
                "trainer_revision": jobs.TRAINER_REVISION,
            }
        )
    )
    scale = stats["used"]["sequences"] if stats["sampled"] else "all"
    per_seed: list[dict[str, Any]] = []
    for seed in seeds:
        cell_name = f"{NAME}__{scale}__e{epochs}__s{seed}"
        cached = load_result(cell_name, checkpoint) if checkpoint else None
        if cached is not None and cached.get("settings") == settings:
            per_seed.append(cached["cell"])
            say(f"{label} seed {seed}: read from {checkpoint}")
            continue
        train, val, test = full.split(seed=seed)
        reward = np.where(train.purchase, R_PURCHASE, R_CLICK).astype(np.float32)
        data = {
            "state": train.state,
            "item": train.item,
            "last": train.last,
            "reward": reward,
            "val_state": val.state,
            "val_item": val.item.astype(np.int64),
        }
        steps_per_epoch = int(np.ceil(len(train) / 256))
        fits = []
        for name in models:
            for g, point in enumerate(grid):
                params = {
                    "arch": "gru4rec",
                    "max_len": STATE_LEN,
                    "gamma": GAMMA,
                    "epochs": epochs,
                    "batch_size": 256,
                    **MODELS[name],
                    **point,
                }
                if name == "GRU-SAC":
                    params["warmup_steps"] = SAC_WARMUP_EPOCHS * steps_per_epoch
                fits.append(
                    {
                        "label": f"{name}__{g}",
                        "params": params,
                        "reward": "reward",
                        "seed": seed,
                        "validate": True,
                        "exclude_seen": False,
                        "patience": 2,
                    }
                )
        # sixteen fits are hours on a laptop GPU: the job folder stays until they are all loaded and
        # checked, so a stop between the last fit and the result costs nothing
        keep = checkpoint.parent / "jobs" / cell_name if checkpoint and isolate else None
        fitted = jobs.fit_models(
            n_items, data, fits, isolate=isolate, device=device, verbose=verbose, keep_dir=keep
        )
        chosen: dict[str, Any] = {}
        for name in models:
            trials = [(fitted[f"{name}__{g}"], point) for g, point in enumerate(grid)]
            best, point = max(trials, key=lambda fp: fp[0].report["best_val"])
            metrics = pe.next_item_metrics(pe.encoder_score_fn(best.model), test, exclude_seen=False)
            chosen[name] = {
                **_row(metrics),
                "n_purchase": metrics["purchase"]["n"],
                "n_click": metrics["click"]["n"],
                "val_ndcg10": best.report["best_val"],
                "best_epoch": best.report["best_epoch"],
                "params": point,
                "all_val": [f.report["best_val"] for f, _ in trials],
                "seconds": sum(f.report["seconds"] for f, _ in trials),
                "worker_restarts": max(f.report.get("worker_restarts", 0) for f, _ in trials),
                "parity_max_abs_diff": best.report["parity_max_abs_diff"],
            }
            say(
                f"{label} seed {seed} {name}: purchase HR@10 {chosen[name]['purchase_hr10']:.4f}, "
                f"click HR@10 {chosen[name]['click_hr10']:.4f}"
            )
        cell = {"seed": seed, "train_events": len(train), "test_events": len(test), "models": chosen}
        if checkpoint:
            save_result(cell_name, {"settings": settings, "cell": cell}, checkpoint)
        per_seed.append(cell)
    keys = [k for k in per_seed[0]["models"][models[0]] if k.startswith(("purchase_", "click_"))]
    summary = {
        name: {key: t_interval([s["models"][name][key] for s in per_seed]) for key in keys} for name in models
    }
    result = {
        "name": NAME,
        "simulated": False,
        "data": stats,
        "full_scale": not stats["sampled"],
        "protocol": "Xin et al. 2020: random 8:1:1 split by sequence, state of 10 items, all events scored over all items",
        "epochs_cap": epochs,
        "grid": list(grid),
        "seeds": list(seeds),
        "trainer_revision": jobs.TRAINER_REVISION,
        "sac_warmup_epochs": SAC_WARMUP_EPOCHS,
        "summary": summary,
        "per_seed": per_seed,
        "paper_table3": PAPER_TABLE3,
        "reassessment_hr20": REASSESSMENT_HR20,
    }
    if save:
        save_result(NAME, result, out_dir)
    return result
