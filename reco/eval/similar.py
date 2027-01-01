"""The "similar items" rail, measured through the serving engine.

A product page asks a policy for substitutes of the product on it. Two things can go wrong with
the answer, and the leaderboard shows neither: the policy may know too few neighbours of the right
product type, so that the fallback fills the rail, and the neighbours it does know may not be what
shoppers turn to.

The task. A shopper's interaction with product `b` in the test period whose previous interaction,
whenever it was, is a different product `a` of the same product type (leaf category). The request
is the product page's own: the rail's surface, `a` as the anchor, nothing else known. One pair per
shopper, so pairs are independent.

    hit@k       b is among the first k of the list the policy built (before exploration samples)
    mrr         1 / rank of b within the first k, else 0
    short       the policy's own candidates did not fill the rail: its fallback stepped in, or
                the rail came back with fewer than k items

It is a proxy. "The next product of the same type" is what this dataset can say about
substitution; it also holds repeat purchases of a consumable's rival and plain coincidence, and a
review is not a page view. The fill rate needs no such caveat: it is a count.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from reco import config
from reco.data.store import TEST, Dataset

SURFACE = "pdp_similar"
POLICIES = ("similar", "similar_blend", "text_similar", "image_similar", "random")
K = 12  # the rail's length
OUT = config.ARTIFACTS / "eval" / "similar.json"


@dataclass(frozen=True)
class Pairs:
    anchor: np.ndarray  # item a
    target: np.ndarray  # item b, the same shopper's next interaction, of a's product type
    ts: np.ndarray  # when b happened (ms)
    n_candidates: int  # shoppers who had such a pair, before sampling


def substitute_pairs(ds: Dataset, split: int = TEST, max_pairs: int | None = 20_000, seed: int = 0) -> Pairs:
    """One (previous product, next product of the same type) pair per shopper, the next in `split`."""
    order = np.lexsort((ds.item, ds.ts, ds.user))  # by shopper, then time
    user, item, ts, part = ds.user[order], ds.item[order], ds.ts[order], ds.split[order]
    follows = np.flatnonzero(
        (user[1:] == user[:-1])
        & (part[1:] == split)
        & (item[1:] != item[:-1])
        & (ds.item_cat[item[1:]] == ds.item_cat[item[:-1]])
    )
    rng = np.random.default_rng(seed)
    # one pair per shopper: a random one of theirs
    follows = follows[rng.permutation(len(follows))]
    _, first = np.unique(user[follows], return_index=True)
    chosen = np.sort(follows[first])
    n = len(chosen)
    if max_pairs is not None and n > max_pairs:
        chosen = np.sort(rng.choice(chosen, size=max_pairs, replace=False))
    return Pairs(
        anchor=item[chosen].astype(np.int64),
        target=item[chosen + 1].astype(np.int64),
        ts=ts[chosen + 1].astype(np.int64),
        n_candidates=n,
    )


def _interval(values: np.ndarray, n_boot: int, seed: int) -> dict[str, float]:
    out = {"value": float(values.mean()) if len(values) else 0.0}
    if n_boot and len(values) > 1:
        rng = np.random.default_rng(seed)
        means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
        out["lo"], out["hi"] = (float(x) for x in np.quantile(means, [0.025, 0.975]))
    return out


def evaluate_policy(
    engine: Any, pairs: Pairs, policy_id: str, k: int = K, n_boot: int = 300, seed: int = 0
) -> dict[str, Any]:
    """Ask the engine for each pair's rail and find the target in the list it built."""
    from reco.serving.engine import RecContext

    if engine.book.get(policy_id) is None:
        raise KeyError(f"unknown policy {policy_id}")
    ranks = np.zeros(len(pairs.anchor), dtype=np.int64)  # 0 = not in the first k
    short = np.zeros(len(pairs.anchor), dtype=bool)
    t0 = time.time()
    for row, (a, b, now) in enumerate(zip(pairs.anchor, pairs.target, pairs.ts, strict=True)):
        slate = engine.recommend(
            RecContext(
                surface=SURFACE, policy_id=policy_id, anchor_item=int(a), k=k, now_ms=int(now), seed=row
            )
        )
        if slate.policy.id != policy_id:
            raise RuntimeError(
                f"{policy_id} is not available (served by {slate.policy.id}); a row must be the policy it names"
            )
        short[row] = bool(slate.fallback_used) or len(slate.items) < k
        top = slate.pool_ids[:k]
        if int(b) in top:
            ranks[row] = top.index(int(b)) + 1
    hit = (ranks > 0).astype(np.float64)
    first3 = ((ranks > 0) & (ranks <= 3)).astype(np.float64)
    mrr = np.where(ranks > 0, 1.0 / np.maximum(ranks, 1), 0.0)
    return {
        "policy": policy_id,
        "n_pairs": len(pairs.anchor),
        f"hit@{k}": _interval(hit, n_boot, seed),
        "hit@3": _interval(first3, n_boot, seed),
        "mrr": _interval(mrr, n_boot, seed),
        "short": _interval(short.astype(np.float64), n_boot, seed),
        "seconds": round(time.time() - t0, 1),
    }


def fill_over_catalog(
    engine: Any, policy_id: str, n_items: int = 4_000, k: int = K, seed: int = 0
) -> dict[str, float]:
    """How often the policy cannot fill the rail, over product pages drawn evenly from the catalog.

    The pairs above start from products somebody interacted with twice over; a product page exists
    for every product, and the ones nobody bought are where interaction neighbours run out.
    """
    from reco.serving.engine import RecContext

    rng = np.random.default_rng(seed)
    n = engine.catalog.n_items
    anchors = rng.choice(n, size=min(n_items, n), replace=False)
    short = fewer = 0
    for row, a in enumerate(anchors):
        slate = engine.recommend(
            RecContext(surface=SURFACE, policy_id=policy_id, anchor_item=int(a), k=k, seed=row)
        )
        short += bool(slate.fallback_used) or len(slate.items) < k
        fewer += len(slate.items) < k  # even the fallback had nothing left within the rail's scope
    pages = max(len(anchors), 1)
    return {"pages": len(anchors), "short": short / pages, "fewer": fewer / pages}


def run(
    ds: Dataset,
    engine: Any,
    policies: tuple[str, ...] = POLICIES,
    max_pairs: int | None = 20_000,
    n_pages: int = 4_000,
    seed: int = 0,
    n_boot: int = 300,
    log: Any = print,
) -> dict[str, Any]:
    pairs = substitute_pairs(ds, max_pairs=max_pairs, seed=seed)
    log(
        f"similar items: {len(pairs.anchor):,} pairs (one a shopper; {pairs.n_candidates:,} shoppers had one)"
    )
    rows, skipped = [], {}
    for policy_id in policies:
        spec = engine.book.get(policy_id)
        missing = [] if spec is None else [m for m in spec.models if engine.models.get(m) is None]
        if spec is None or missing:
            skipped[policy_id] = "not defined" if spec is None else "no artifact for " + ", ".join(missing)
            continue
        row = evaluate_policy(engine, pairs, policy_id, n_boot=n_boot, seed=seed)
        row["catalog"] = fill_over_catalog(engine, policy_id, n_items=n_pages, seed=seed)
        row["retrievers"] = [r.model for r in spec.retrievers]
        rows.append(row)
        log(
            f"similar items {policy_id}: hit@{K} {row[f'hit@{K}']['value']:.4f}  mrr {row['mrr']['value']:.4f}  "
            f"short on {row['short']['value']:.1%} of pairs, {row['catalog']['short']:.1%} of catalog pages "
            f"({row['seconds']:.0f}s)"
        )
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset_version": ds.version,
        "surface": SURFACE,
        "k": K,
        "split": "test",
        "seed": seed,
        "n_pairs": len(pairs.anchor),
        "shoppers_with_a_pair": pairs.n_candidates,
        "task": "the shopper's next interaction, in the test period, with another product of the anchor's type",
        "rows": rows,
        "skipped": skipped,
    }


def write(result: dict[str, Any], path: Path | None = None) -> Path:
    path = Path(path or OUT)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return path
