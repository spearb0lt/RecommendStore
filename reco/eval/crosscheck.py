"""Cross-check of the metric code against another library.

Metric definitions differ between recommender libraries (Tamm et al., arXiv:2206.12858), so a
number is only comparable with someone else's when the definitions are known to agree. This module
writes what a second implementation needs to score exactly what this project scored: the ranked
lists of one model for the evaluated users, the relevant items of those users, and this project's
own metric values. `scripts/rectools_crosscheck.py` then scores the same lists with RecTools, in an
environment of its own, and compares.

Nothing here imports the other library.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reco import config
from reco.data.store import TEST, VAL, Dataset
from reco.eval.evaluator import EvalConfig, evaluate, evaluation_users, rank_users
from reco.models.base import Recommender

OUT_DIR = config.ARTIFACTS / "eval" / "checks" / "rectools"
COMPARED = ("recall", "precision", "ndcg", "mrr", "hitrate")


def export(model: Recommender, ds: Dataset, cfg: EvalConfig, out_dir: Path = OUT_DIR) -> dict[str, Any]:
    """
    Write `reco.parquet` (user_id, item_id, rank from 1), `interactions.parquet` (user_id, item_id:
    the relevant items, one row per pair) and `ours.json` for the users `evaluate` scores under
    `cfg`. The lists come from `rank_users`, the function `evaluate` itself ranks with.
    """
    hist = ds.histories(cfg.split - 1)
    targets = ds.targets(cfg.split)
    n_targets = np.asarray(targets.sum(axis=1)).ravel().astype(np.int64)
    users = evaluation_users(n_targets, hist.lengths(), cfg)
    kmax = max(cfg.ks)
    top = rank_users(model, ds, hist, users, kmax, cfg)

    reco = pl.DataFrame(
        {
            "user_id": np.repeat(users, kmax).astype(np.int64),
            "item_id": top.ravel().astype(np.int64),
            "rank": np.tile(np.arange(1, kmax + 1, dtype=np.int64), len(users)),
        }
    )
    relevant = targets[users].tocoo()
    interactions = pl.DataFrame(
        {"user_id": users[relevant.row].astype(np.int64), "item_id": relevant.col.astype(np.int64)}
    ).unique(maintain_order=True)

    result = evaluate(model, ds, cfg)
    ours = {f"{name}@{k}": float(result.metrics[f"{name}@{k}"]["value"]) for name in COMPARED for k in cfg.ks}
    summary = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset_version": ds.version,
        "model": model.name,
        "split": {VAL: "val", TEST: "test"}.get(cfg.split, str(cfg.split)),
        "n_users": len(users),
        "n_items": int(ds.n_items),
        "ks": list(cfg.ks),
        "seen_items_excluded": bool(cfg.exclude_seen),
        "relevant_pairs": int(interactions.height),
        "definitions": {
            "recall": "hits in the top k / all relevant items of the user",
            "precision": "hits in the top k / k",
            "ndcg": "binary gains, log2 discount, ideal DCG over min(relevant, k) items",
            "mrr": "1 / rank of the first hit in the top k, else 0",
            "hitrate": "1 if any hit in the top k",
            "average": "mean over the evaluated users",
        },
        "ours": ours,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    reco.write_parquet(out_dir / "reco.parquet")
    interactions.write_parquet(out_dir / "interactions.parquet")
    (out_dir / "ours.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
