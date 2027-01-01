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

Two more rails are served by the same kind of policy and are measured the same way, each with the
request its page sends and a pair that fits its promise (`TASKS`):

    wishlist_cheaper      a saved product `a`; `b` is of the same type and costs at most 90% of it
    home_because_viewed   the last viewed product `a`; `b` is whatever the shopper turned to next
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
class Task:
    surface: str
    label: str  # how the log names it
    task: str  # what a pair is, in a sentence
    policies: tuple[str, ...]
    pages: bool = False  # the rail is seeded by the page, so a full rail is also counted over the catalog


TASKS: dict[str, Task] = {
    t.surface: t
    for t in (
        Task(
            SURFACE,
            "similar items",
            "the shopper's next interaction, in the test period, with another product of the anchor's type",
            POLICIES,
            pages=True,
        ),
        Task(
            "wishlist_cheaper",
            "cheaper alternatives",
            "the shopper's next interaction, in the test period, with another product of the same type that "
            "costs at most 90% of the previous one's price; the previous product is the saved one",
            POLICIES,
        ),
        Task(
            "home_because_viewed",
            "because you viewed",
            "the shopper's next interaction, in the test period, with any other product; the previous product "
            "is the last one viewed",
            ("similar", "similar_blend", "itemknn", "rp3beta", "text_similar", "image_similar", "random"),
        ),
    )
}


def out_path(surface: str = SURFACE) -> Path:
    return OUT if surface == SURFACE else OUT.with_name(f"similar_{surface}.json")


@dataclass(frozen=True)
class Pairs:
    anchor: np.ndarray  # item a
    target: np.ndarray  # item b, the same shopper's next interaction, of a's product type
    ts: np.ndarray  # when b happened (ms)
    n_candidates: int  # shoppers who had such a pair, before sampling


def _fits(ds: Dataset, surface: str, prev: np.ndarray, nxt: np.ndarray) -> np.ndarray:
    """Which (previous product, next product) pairs are what `surface` promises to show."""
    from reco.serving.engine import CHEAPER_MAX_RATIO

    if surface == "home_because_viewed":
        return np.ones(len(prev), dtype=bool)
    same_type = ds.item_cat[nxt] == ds.item_cat[prev]
    if surface == "wishlist_cheaper":
        a, b = ds.item_price[prev], ds.item_price[nxt]
        return same_type & (a > 0) & (b > 0) & (b <= a * CHEAPER_MAX_RATIO)
    return same_type


def substitute_pairs(
    ds: Dataset, split: int = TEST, max_pairs: int | None = 20_000, seed: int = 0, surface: str = SURFACE
) -> Pairs:
    """One (previous product, next product) pair per shopper, the next in `split` and such as the
    surface promises: of the same type for the similar rail, cheaper too for the cheaper rail."""
    order = np.lexsort((ds.item, ds.ts, ds.user))  # by shopper, then time
    user, item, ts, part = ds.user[order], ds.item[order], ds.ts[order], ds.split[order]
    follows = np.flatnonzero(
        (user[1:] == user[:-1])
        & (part[1:] == split)
        & (item[1:] != item[:-1])
        & _fits(ds, surface, item[:-1], item[1:])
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


def _request(surface: str, policy_id: str, a: int, now: int, k: int, row: int) -> Any:
    """The request the surface's own page sends for product `a`, and nothing else known."""
    from reco.serving.engine import RecContext

    where: dict[str, Any] = {
        SURFACE: {"anchor_item": a},
        "wishlist_cheaper": {"wishlist": [a]},
        "home_because_viewed": {"viewed": [a], "history": [a]},
    }[surface]
    return RecContext(surface=surface, policy_id=policy_id, k=k, now_ms=now, seed=row, **where)


def evaluate_policy(
    engine: Any,
    pairs: Pairs,
    policy_id: str,
    k: int = K,
    n_boot: int = 300,
    seed: int = 0,
    surface: str = SURFACE,
) -> dict[str, Any]:
    """Ask the engine for each pair's rail and find the target in the list it built."""
    if engine.book.get(policy_id) is None:
        raise KeyError(f"unknown policy {policy_id}")
    ranks = np.zeros(len(pairs.anchor), dtype=np.int64)  # 0 = not in the first k
    short = np.zeros(len(pairs.anchor), dtype=bool)
    t0 = time.time()
    for row, (a, b, now) in enumerate(zip(pairs.anchor, pairs.target, pairs.ts, strict=True)):
        slate = engine.recommend(_request(surface, policy_id, int(a), int(now), k, row))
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
    policies: tuple[str, ...] | None = None,
    max_pairs: int | None = 20_000,
    n_pages: int = 4_000,
    seed: int = 0,
    n_boot: int = 300,
    log: Any = print,
    surface: str = SURFACE,
) -> dict[str, Any]:
    task = TASKS[surface]
    policies = task.policies if policies is None else policies
    pairs = substitute_pairs(ds, max_pairs=max_pairs, seed=seed, surface=surface)
    log(f"{task.label}: {len(pairs.anchor):,} pairs (one a shopper; {pairs.n_candidates:,} shoppers had one)")
    rows, skipped = [], {}
    for policy_id in policies:
        spec = engine.book.get(policy_id)
        missing = [] if spec is None else [m for m in spec.models if engine.models.get(m) is None]
        if spec is None or missing:
            skipped[policy_id] = "not defined" if spec is None else "no artifact for " + ", ".join(missing)
            continue
        row = evaluate_policy(engine, pairs, policy_id, n_boot=n_boot, seed=seed, surface=surface)
        over_pages = ""
        if task.pages:
            row["catalog"] = fill_over_catalog(engine, policy_id, n_items=n_pages, seed=seed)
            over_pages = f", {row['catalog']['short']:.1%} of catalog pages"
        row["retrievers"] = [r.model for r in spec.retrievers]
        rows.append(row)
        log(
            f"{task.label} {policy_id}: hit@{K} {row[f'hit@{K}']['value']:.4f}  mrr {row['mrr']['value']:.4f}  "
            f"short on {row['short']['value']:.1%} of pairs{over_pages} ({row['seconds']:.0f}s)"
        )
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset_version": ds.version,
        "surface": surface,
        "k": K,
        "split": "test",
        "seed": seed,
        "n_pairs": len(pairs.anchor),
        "shoppers_with_a_pair": pairs.n_candidates,
        "task": task.task,
        "rows": rows,
        "skipped": skipped,
    }


def write(result: dict[str, Any], path: Path | None = None) -> Path:
    path = Path(path or out_path(result.get("surface", SURFACE)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return path


# ------------------------------------------------------------------ the Lab page

LAB_KIND = "rails"


def _ci(cell: dict[str, float]) -> dict[str, float | None]:
    return {"value": cell["value"], "ci_low": cell.get("lo"), "ci_high": cell.get("hi")}


def _section(result: dict[str, Any], names: dict[str, str]) -> dict[str, Any]:
    from reco.serving.policy import SURFACES

    surface, k, rows = result["surface"], result["k"], result["rows"]
    pages = any("catalog" in r for r in rows)
    table = [
        {
            "policy": names.get(r["policy"], r["policy"]),
            "id": r["policy"],
            "hit": _ci(r[f"hit@{k}"]),
            "hit3": _ci(r["hit@3"]),
            "mrr": _ci(r["mrr"]),
            "short": r["short"]["value"],
            **({"pages": r["catalog"]["short"]} if "catalog" in r else {}),
            "sources": ", ".join(r.get("retrievers", [])),
        }
        for r in rows
    ]
    skipped = result.get("skipped") or {}
    return {
        "id": surface,
        "title": SURFACES[surface].title if surface in SURFACES else surface,
        "text": (
            f"A pair is {result['task']}. {result['n_pairs']:,} pairs, one a shopper, of "
            f"{result['shoppers_with_a_pair']:,} shoppers who had one. The rail is asked for the first product "
            "the way its page asks, through the serving engine, and the second product is looked for among the "
            f"first {k} of the list the policy built, before exploration samples from it.\n\n"
            "Short: the policy's own candidates did not fill the rail, so its fallback stepped in or fewer than "
            f"{k} products came back."
        ),
        "blocks": [
            {
                "type": "bar",
                "title": f"Hit rate in the first {k}",
                "y_label": f"Hit@{k}",
                "categories": [r["policy"] for r in table],
                "series": [
                    {
                        "name": f"Hit@{k}",
                        "values": [r["hit"]["value"] for r in table],
                        "errors": [
                            [r["hit"]["ci_low"], r["hit"]["ci_high"]]
                            for r in table
                            if r["hit"]["ci_low"] is not None
                        ]
                        or None,
                    }
                ],
                "horizontal": True,
            },
            {
                "type": "table",
                "columns": [
                    {"key": "policy", "label": "Policy", "format": "text"},
                    {"key": "hit", "label": f"Hit@{k}", "format": "ci", "align": "right"},
                    {"key": "hit3", "label": "Hit@3", "format": "ci", "align": "right"},
                    {"key": "mrr", "label": "MRR", "format": "ci", "align": "right"},
                    {"key": "short", "label": "Short, pairs", "format": "percent", "align": "right"},
                    *(
                        [
                            {
                                "key": "pages",
                                "label": "Short, catalog pages",
                                "format": "percent",
                                "align": "right",
                            }
                        ]
                        if pages
                        else []
                    ),
                ],
                "rows": table,
                "caption": "95% bootstrap intervals over pairs. Retrievers: "
                + "; ".join(f"{r['policy']}: {r['sources']}" for r in table if r["sources"])
                + "."
                + (
                    " Not measured: " + "; ".join(f"{n} ({why})" for n, why in sorted(skipped.items())) + "."
                    if skipped
                    else ""
                ),
            },
        ],
    }


def lab_doc(
    results: list[dict[str, Any]], fills: list[dict[str, Any]] | None = None, allowance: float | None = None
) -> dict[str, Any]:
    """The Lab page "Similar rails" from the stored results of this study (one per rail) and the
    stored rail-fill counts of the promotion check (`reco ops measure-fill`)."""
    from reco.serving.policy import load_policies

    book = load_policies()
    names = {pid: spec.name for pid, spec in book.policies.items()}
    sections = [_section(r, names) for r in results]
    first = results[0]
    by = {r["policy"]: r for r in first["rows"]}
    k = first["k"]
    summary = (
        f"{len(results)} rails of similar products, measured through the serving engine on the test period."
    )
    if {"similar", "similar_blend"} <= set(by) and first["surface"] == SURFACE:
        a, b = by["similar"], by["similar_blend"]
        summary = (
            f"On the product page, interaction neighbours alone leave the rail short on "
            f"{a['catalog']['short']:.0%} of catalog pages. Merged with description and photo neighbours they "
            f"leave it short on {b['catalog']['short']:.0%}, and the product a shopper turned to next is in the "
            f"first {k} more often: {b[f'hit@{k}']['value']:.3f} against {a[f'hit@{k}']['value']:.3f}."
        )
    fills = sorted(fills or [], key=lambda f: (f["surface"], f["short"] or 0.0))
    if fills:
        sections.append(
            {
                "id": "fill",
                "title": "Can a policy fill the rail by itself?",
                "text": (
                    "The promotion gate judges models from their test rows, and a rail serves a policy. A policy "
                    "can be accurate where it has candidates and have too few of them for the rail, and no test "
                    "row shows that. So a promotion also compares how often the challenger and the champion are "
                    "short of a full slate on the same requests"
                    + (
                        f": the challenger may be short on at most {allowance * 100:g} points more."
                        if allowance is not None
                        else "."
                    )
                    + "\n\nA rail seeded by the product on the page is asked for products drawn evenly from the "
                    "catalog, because every product has a page. Any other rail is asked with sampled shopper "
                    "histories."
                ),
                "blocks": [
                    {
                        "type": "table",
                        "columns": [
                            {"key": "surface", "label": "Surface", "format": "text"},
                            {"key": "policy", "label": "Policy", "format": "text"},
                            {"key": "short", "label": "Short of a full slate", "format": "percent", "align": "right"},
                            {"key": "fewer", "label": "Fewer than the rail shows", "format": "percent", "align": "right"},
                            {"key": "requests", "label": "Requests", "format": "integer", "align": "right"},
                            {"key": "asked_with", "label": "Asked with", "format": "text"},
                            {"key": "measured", "label": "Measured", "format": "text"},
                        ],
                        "rows": [
                            {
                                "surface": f["surface"],
                                "policy": f["policy"],
                                "short": f["short"],
                                "fewer": f.get("fewer"),
                                "requests": f["requests"],
                                "asked_with": f.get("asked_with", ""),
                                "measured": str(f.get("measured_at", ""))[:10],
                            }
                            for f in fills
                        ],
                        "caption": "Stored by the command reco ops measure-fill and read by reco ops promote.",
                    }
                ],
            }
        )  # fmt: skip
    sections.append(
        {
            "id": "limits",
            "title": "What these numbers are not",
            "text": "",
            "blocks": [
                {
                    "type": "note",
                    "tone": "warning",
                    "text": "The pairs are a proxy. The next product of the same type is what a review dataset "
                    "can say about substitution: it also holds coincidence, and a review is not a page view. "
                    "Whether a rail is filled is a count and needs no such caveat. The weights of the merged "
                    "policy were set by hand, not tuned.",
                }
            ],
        }
    )
    return {
        "kind": LAB_KIND,
        "generated_at": max(r["generated_at"] for r in results),
        "data": {
            "title": "Similar rails",
            "summary": summary,
            "badges": [
                {"label": f"dataset {first['dataset_version']}", "tone": "neutral"},
                {"label": "test period", "tone": "info"},
            ],
            "sections": sections,
        },
    }


def write_lab(lab_dir: Path | None = None) -> Path | None:
    """Build the Lab page from whatever this study and `reco ops measure-fill` have stored."""
    from reco.eval import runner
    from reco.ops import fill, gate

    results = []
    for surface in TASKS:
        path = out_path(surface)
        if path.is_file():
            results.append(json.loads(path.read_text(encoding="utf-8")))
    if not results:
        return None
    fills = []
    for path in sorted(fill.fill_dir().glob("*.json")):
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if stored.get("short") is not None:
            fills.append(stored)
    out = Path(lab_dir or runner.LAB_DIR)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{LAB_KIND}.json"
    doc = lab_doc(results, fills, gate.load_config().max_short_increase)
    path.write_text(json.dumps(doc, indent=2, default=float), encoding="utf-8")
    return path
