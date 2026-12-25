"""Basket completion and bundle evaluation (PLAN.md section 7.5, point 6).

Task. Take the last basket of a user inside a period (a basket is that user's purchases on one
UTC day, two items or more), remove one item at random and call the rest the cart. A model sees
the cart only and ranks the catalog; the question is whether the removed item comes back.

Two readings are reported:

open        every item except the cart may be recommended.
complement  items of a product type (leaf category) already in the cart are not eligible, as on
            the storefront's complement surfaces. Only tasks whose removed item is of another
            product type can be solved under this rule, and they are scored separately.

The usual rule holds: the complement model is tuned on VALIDATION baskets with models fitted on
TRAIN, refitted on TRAIN+VALIDATION, and TEST baskets are scored once with that saved model. The
other models are read from the same two model directories the leaderboard uses.

Bundles. For the same test baskets an anchor item is drawn from the basket and a bundle is built
from a model's neighbours with the storefront's own rule (`reco.serving.bundles.pick_addons`). A
bundle is a hit when an add-on was really bought in that basket.

(user, item) pairs are unique in this dataset (the earliest review is kept), so repeat purchases
cannot be observed and a personal-frequency baseline has nothing to count. That is a limit of the
data, stated here and in the Lab.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from reco import config
from reco.data.store import TEST, TRAIN, VAL, Dataset
from reco.eval import runner
from reco.eval.metrics import bootstrap_ci
from reco.eval.zoo import ZOO
from reco.models import load_model
from reco.models.base import HistoryBatch, Recommender
from reco.rank.candidates import NO_EVIDENCE_AT_ZERO, top_n_rows
from reco.serving.bundles import ADDON_PRICE_CEILING, MAX_ADDONS, pick_addons

KS = (5, 10, 20)
COMPARED = (
    "complement",
    "copurchase",
    "rp3beta",
    "itemknn",
    "ease",
    "als",
    "bpr",
    "twotower",
    "sasrec",
    "text_emb",
    "trending",
    "popular",
)
BUNDLE_MODELS = ("complement", "copurchase", "rp3beta", "itemknn")
OBJECTIVE = ("complement", "cross", "ndcg@10")  # scope, task subset, metric: what tuning maximises


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@dataclass
class BasketTasks:
    split: int
    users: np.ndarray  # [T]
    carts: list[np.ndarray]  # the basket without the removed item
    target: np.ndarray  # [T] the removed item
    cross: np.ndarray  # [T] bool: the removed item's leaf differs from every cart item's leaf
    n_baskets: int  # eligible last baskets before sampling

    def __len__(self) -> int:
        return len(self.target)


def basket_tasks(
    ds: Dataset,
    split: int,
    max_tasks: int | None = 20_000,
    seed: int = 7,
    min_size: int = 2,
    max_size: int = 30,
) -> BasketTasks:
    """One leave-one-out task from each user's last basket in `split`."""
    m = ds.split == split
    frame = pl.DataFrame({"u": ds.user[m], "i": ds.item[m], "b": ds.basket[m], "t": ds.ts[m]})
    baskets = (
        frame.group_by("b")
        .agg(pl.col("u").first(), pl.col("i").unique().sort(), pl.col("t").max())
        .with_columns(pl.col("i").list.len().alias("n"))
        .filter((pl.col("n") >= min_size) & (pl.col("n") <= max_size))
        .sort(["u", "t", "b"])
        .group_by("u", maintain_order=True)
        .last()
        .sort("u")
    )
    n_baskets = baskets.height
    rng = np.random.default_rng(seed)
    pick = np.arange(n_baskets)
    if max_tasks and n_baskets > max_tasks:
        pick = np.sort(rng.choice(n_baskets, size=max_tasks, replace=False))
    users = baskets["u"].to_numpy()[pick]
    rows = baskets["i"].to_list()
    leaf = ds.item_cat
    carts: list[np.ndarray] = []
    target = np.empty(len(pick), dtype=np.int64)
    cross = np.empty(len(pick), dtype=bool)
    for j, row_ix in enumerate(pick):
        items = np.asarray(rows[int(row_ix)], dtype=np.int32)
        out = int(rng.integers(0, len(items)))
        cart = np.delete(items, out)
        carts.append(cart)
        target[j] = int(items[out])
        cross[j] = bool(leaf[items[out]] not in set(leaf[cart].tolist()))
    return BasketTasks(split, users.astype(np.int64), carts, target, cross, n_baskets)


def _ranks(
    model: Recommender, ds: Dataset, tasks: BasketTasks, scope: str, depth: int, batch: int = 512
) -> tuple[np.ndarray, np.ndarray]:
    """For every task: the removed item's rank (0-based, -1 when not in the top `depth`), and the ids
    of the top `depth` items (-1 where the model had nothing more to offer)."""
    n = len(tasks)
    rank = np.full(n, -1, dtype=np.int64)
    top = np.full((n, depth), -1, dtype=np.int64)
    leaf = ds.item_cat
    for start in range(0, n, batch):
        sl = slice(start, min(n, start + batch))
        carts = tasks.carts[sl]
        scores = np.asarray(model.score(HistoryBatch(items=carts)), dtype=np.float64)
        if model.family in NO_EVIDENCE_AT_ZERO:
            scores[scores <= 0] = -np.inf
        for r, cart in enumerate(carts):
            scores[r, cart] = -np.inf
            if scope == "complement":
                scores[r, np.isin(leaf, leaf[cart])] = -np.inf
        ids, vals = top_n_rows(scores, depth)
        ids = np.where(np.isfinite(vals), ids, -1)
        top[sl] = ids
        hit = ids == tasks.target[sl][:, None]
        rank[sl] = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
    return rank, top


def _summary(values: np.ndarray, seed: int = 0) -> dict[str, float]:
    mean, lo, hi = bootstrap_ci(values, seed=seed)
    return {"value": mean, "ci_low": lo, "ci_high": hi}


def evaluate(model: Recommender, ds: Dataset, tasks: BasketTasks, scope: str = "open") -> dict[str, Any]:
    """Hit rate, MRR and NDCG for the removed item, on all tasks and on the cross-type tasks."""
    depth = max(KS)
    rank, top = _ranks(model, ds, tasks, scope, depth)
    found = rank >= 0
    per_task: dict[str, np.ndarray] = {}
    for k in KS:
        per_task[f"hit@{k}"] = (found & (rank < k)).astype(np.float64)
    in10 = found & (rank < 10)
    place = np.maximum(rank, 0)  # only read where the item was found
    per_task["mrr@10"] = np.where(in10, 1.0 / (place + 1.0), 0.0)
    per_task["ndcg@10"] = np.where(in10, 1.0 / np.log2(place + 2.0), 0.0)
    out: dict[str, Any] = {"scope": scope, "n": len(tasks), "n_cross": int(tasks.cross.sum())}
    out["all"] = {name: _summary(v) for name, v in per_task.items()}
    out["cross"] = {name: _summary(v[tasks.cross]) for name, v in per_task.items()}
    top10 = top[:, :10]
    shown = top10 >= 0
    leaf = ds.item_cat
    other_type = np.zeros_like(shown)
    for r, cart in enumerate(tasks.carts):
        row = top10[r][shown[r]]
        other_type[r, : len(row)] = ~np.isin(leaf[row], leaf[cart])
    out["answered"] = float(shown.any(axis=1).mean())  # tasks for which the model recommends anything
    out["filled@10"] = float(shown.mean())  # how full the ten slots are on average
    out["other_type_share@10"] = float(other_type.sum() / max(1, shown.sum()))
    out["coverage@10"] = float(len(np.unique(top10[shown])) / ds.n_items)
    return out


def objective(result: dict[str, Any]) -> float:
    return float(result[OBJECTIVE[1]][OBJECTIVE[2]]["value"])


# ---------------------------------------------------------------------------------------- bundles
def bundle_eval(
    model: Recommender,
    ds: Dataset,
    tasks: BasketTasks,
    ceiling: float | None = ADDON_PRICE_CEILING,
    pool: int = 20,
    seed: int = 11,
    batch: int = 512,
) -> dict[str, Any]:
    """Build one bundle per test basket around a random anchor from it and check it against the basket.

    The candidates are the model's `pool` best neighbours of the anchor of another product type.
    """
    rng = np.random.default_rng(seed)
    leaf, price = ds.item_cat, ds.item_price
    n = len(tasks)
    offered = np.zeros(n, dtype=bool)
    hit = np.zeros(n, dtype=bool)
    size = np.zeros(n, dtype=np.int64)
    ratio = np.full(n, np.nan)
    anchors = np.empty(n, dtype=np.int64)
    truth: list[set[int]] = []
    for j, cart in enumerate(tasks.carts):
        basket = np.append(cart, tasks.target[j])
        a = int(basket[int(rng.integers(0, len(basket)))])
        anchors[j] = a
        truth.append({int(i) for i in basket if int(i) != a})
    for start in range(0, n, batch):
        sl = slice(start, min(n, start + batch))
        hist = [np.asarray([a], dtype=np.int32) for a in anchors[sl]]
        scores = np.asarray(model.score(HistoryBatch(items=hist)), dtype=np.float64)
        if model.family in NO_EVIDENCE_AT_ZERO:
            scores[scores <= 0] = -np.inf
        for r, a in enumerate(anchors[sl]):
            scores[r, leaf == leaf[a]] = -np.inf
        ids, vals = top_n_rows(scores, pool)
        for r, a in enumerate(anchors[sl]):
            j = start + r
            cands = ids[r][np.isfinite(vals[r])]
            chosen = pick_addons(cands.tolist(), leaf, price, int(a), MAX_ADDONS, ceiling)
            if not chosen:
                continue
            offered[j] = True
            size[j] = len(chosen)
            hit[j] = bool(truth[j] & set(chosen))
            ratio[j] = float(price[chosen].sum() / max(float(price[a]), 1e-6))
    made = offered.sum()
    return {
        "n": n,
        "ceiling": ceiling,
        "offered": float(offered.mean()),
        "hit": _summary(hit.astype(np.float64)),
        "hit_when_offered": _summary(hit[offered].astype(np.float64)) if made else None,
        "mean_addons": float(size[offered].mean()) if made else 0.0,
        "median_price_ratio": float(np.nanmedian(ratio)) if made else None,
    }


# ------------------------------------------------------------------------------------------ runs
def _load(name: str, split: int) -> Recommender | None:
    base = runner.MODEL_TRAIN_DIR if split == VAL else runner.MODEL_DIR
    path = base / name
    if not (path / "model.json").exists():
        return None
    try:
        return load_model(path)
    except Exception as exc:
        _log(f"complements: could not load {name} from {path.name}: {exc}")
        return None


def tune(ds: Dataset, tasks: BasketTasks, trials: int = 8, seed: int = 0) -> dict[str, Any]:
    """Random search for the complement model: fit on TRAIN, score VALIDATION baskets."""
    entry = ZOO["complement"]
    rng = np.random.default_rng(seed)
    history: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for trial in range(max(1, trials)):
        params = dict(entry.defaults)
        if trial > 0:
            params.update({k: sample(rng) for k, sample in entry.space.items()})
        model = entry.cls(**params)
        model.name = entry.name
        t0 = time.time()
        model.fit(ds, TRAIN)
        result = evaluate(model, ds, tasks, OBJECTIVE[0])
        value = objective(result)
        history.append(
            {"trial": trial, "params": params, "value": value, "fit_seconds": round(time.time() - t0, 1)}
        )
        _log(f"complement trial {trial}: {OBJECTIVE[2]}={value:.4f} ({time.time() - t0:.0f}s) {params}")
        if best is None or value > best["value"]:
            best = {"params": params, "value": value, "trial": trial}
    assert best is not None
    return {"best": best, "history": history, "objective": list(OBJECTIVE), "n_tasks": len(tasks)}


def _score_all(ds: Dataset, tasks: BasketTasks, names: tuple[str, ...]) -> tuple[dict[str, Any], list[str]]:
    rows: dict[str, Any] = {}
    missing: list[str] = []
    for name in names:
        model = _load(name, tasks.split)
        if model is None:
            missing.append(name)
            continue
        t0 = time.time()
        rows[name] = {
            "family": model.family,
            "open": evaluate(model, ds, tasks, "open"),
            "complement": evaluate(model, ds, tasks, "complement"),
        }
        got = rows[name]["complement"]["cross"]["hit@10"]["value"]
        _log(f"complements {name}: cross-type hit@10={got:.4f} ({time.time() - t0:.0f}s)")
    return rows, missing


def run(
    ds: Dataset, trials: int = 8, max_tasks: int | None = 20_000, seed: int = 0, save: bool = True
) -> dict[str, Any]:
    val_tasks = basket_tasks(ds, VAL, max_tasks)
    test_tasks = basket_tasks(ds, TEST, max_tasks)
    _log(
        f"complements: {len(val_tasks):,} validation and {len(test_tasks):,} test baskets "
        f"({val_tasks.cross.mean():.1%} / {test_tasks.cross.mean():.1%} cross-type)"
    )
    tuning = tune(ds, val_tasks, trials, seed)
    entry = ZOO["complement"]
    params = tuning["best"]["params"]

    on_train = entry.cls(**params)
    on_train.name = entry.name
    on_train.fit(ds, TRAIN)
    final = entry.cls(**params)
    final.name = entry.name
    t0 = time.time()
    final.fit(ds, VAL)
    fit_seconds = round(time.time() - t0, 1)
    if save:
        on_train.save(runner.MODEL_TRAIN_DIR / entry.name)
        final.save(runner.MODEL_DIR / entry.name)
        path = config.CONFIGS / "models" / f"{entry.name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "model": entry.name,
            "params": runner._plain(params),
            "tuned_on": "validation baskets (leave one out), complement scope, cross-type tasks",
            "val_ndcg@10": round(float(tuning["best"]["value"]), 5),
            "trials": len(tuning["history"]),
        }
        path.write_text(yaml.safe_dump(doc, sort_keys=False), newline="\n")

    val_rows, val_missing = _score_all(ds, val_tasks, COMPARED)
    test_rows, test_missing = _score_all(ds, test_tasks, COMPARED)
    bundles: dict[str, Any] = {}
    for name in BUNDLE_MODELS:
        model = _load(name, TEST)
        if model is None:
            continue
        bundles[name] = {
            "with_ceiling": bundle_eval(model, ds, test_tasks, ADDON_PRICE_CEILING),
            "no_ceiling": bundle_eval(model, ds, test_tasks, None),
        }
        _log(f"bundles {name}: hit={bundles[name]['with_ceiling']['hit']['value']:.4f}")
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset_version": ds.version,
        "ks": list(KS),
        "tasks": {
            "val": {
                "n": len(val_tasks),
                "baskets": val_tasks.n_baskets,
                "cross_share": float(val_tasks.cross.mean()),
            },
            "test": {
                "n": len(test_tasks),
                "baskets": test_tasks.n_baskets,
                "cross_share": float(test_tasks.cross.mean()),
            },
        },
        "tuning": tuning,
        "complement_meta": {**runner._plain(final.meta), "fit_seconds": fit_seconds},
        "val": val_rows,
        "test": test_rows,
        "missing": {"val": val_missing, "test": test_missing},
        "bundles": bundles,
        "bundle_rule": {"max_addons": MAX_ADDONS, "price_ceiling": ADDON_PRICE_CEILING},
    }


# -------------------------------------------------------------------------------------- Lab page
def _row(name: str, r: dict[str, Any], scope: str, subset: str) -> dict[str, Any]:
    m = r[scope][subset]
    return {
        "model": name,
        "family": r["family"],
        "hit5": m["hit@5"]["value"],
        "hit10": m["hit@10"],
        "hit20": m["hit@20"]["value"],
        "ndcg10": m["ndcg@10"]["value"],
        "other": r[scope]["other_type_share@10"],
        "answered": r[scope]["answered"],
        "coverage": r[scope]["coverage@10"],
    }


def _table(rows: dict[str, Any], scope: str, subset: str, caption: str) -> dict[str, Any]:
    body = sorted((_row(n, r, scope, subset) for n, r in rows.items()), key=lambda x: -x["hit10"]["value"])
    return {
        "type": "table",
        "columns": [
            {"key": "model", "label": "Model", "format": "text"},
            {"key": "family", "label": "Family", "format": "text"},
            {"key": "hit5", "label": "Hit@5", "format": "number", "align": "right"},
            {"key": "hit10", "label": "Hit@10", "format": "ci", "align": "right"},
            {"key": "hit20", "label": "Hit@20", "format": "number", "align": "right"},
            {"key": "ndcg10", "label": "NDCG@10", "format": "number", "align": "right"},
            {"key": "other", "label": "Other product type", "format": "percent", "align": "right"},
            {"key": "answered", "label": "Carts answered", "format": "percent", "align": "right"},
            {"key": "coverage", "label": "Coverage@10", "format": "percent", "align": "right"},
        ],
        "rows": body,
        "caption": caption,
    }


def lab_doc(result: dict[str, Any]) -> dict[str, Any]:
    test = result["test"]
    t = result["tasks"]["test"]
    ranked = sorted(test, key=lambda n: -test[n]["complement"]["cross"]["hit@10"]["value"])
    best = ranked[0] if ranked else "n/a"
    best_hit = test[best]["complement"]["cross"]["hit@10"]["value"] if ranked else 0.0
    pop_hit = test["popular"]["complement"]["cross"]["hit@10"]["value"] if "popular" in test else None
    summary = (
        f"Given a cart with one item removed, {best} puts the removed item in its top ten for "
        f"{best_hit:.1%} of test baskets whose missing item is of another product type"
    )
    summary += f"; the popularity list manages {pop_hit:.1%}." if pop_hit is not None else "."
    if len(ranked) > 1:
        first = test[best]["complement"]["cross"]["hit@10"]
        second = test[ranked[1]]["complement"]["cross"]["hit@10"]
        if second["ci_high"] >= first["ci_low"]:
            summary += (
                f" The lead over {ranked[1]} ({second['value']:.1%}) is inside the bootstrap interval, "
                "so the two are not separated by this test."
            )
    bundle_rows = []
    for name, b in result["bundles"].items():
        for label, key in (("with price ceiling", "with_ceiling"), ("no price ceiling", "no_ceiling")):
            r = b[key]
            bundle_rows.append(
                {
                    "model": name,
                    "rule": label,
                    "offered": r["offered"],
                    "hit": r["hit"],
                    "hit_offered": (r["hit_when_offered"] or {}).get("value"),
                    "addons": r["mean_addons"],
                    "ratio": r["median_price_ratio"],
                }
            )
    trials = result["tuning"]["history"]
    best_trial = result["tuning"]["best"]
    meta = result["complement_meta"]
    missing = sorted(set(result["missing"]["test"]))
    rule = result["bundle_rule"]
    sections = [
        {
            "id": "task",
            "title": "The task",
            "text": (
                "A basket is one shopper's purchases on one day. For each shopper's last basket in the "
                "test period one item is removed at random; the rest is the cart. A model sees the cart "
                "only and ranks the catalog.\n\n"
                f"{t['n']:,} test baskets were scored (of {t['baskets']:,} eligible). In "
                f"{t['cross_share']:.1%} of them the removed item is a different product type from "
                "everything left in the cart: those are the complement cases. The others are a second "
                "item of a type already in the cart, which the storefront's complement surfaces "
                "deliberately do not recommend."
            ),
            "blocks": [
                {
                    "type": "cards",
                    "items": [
                        {"label": "Test baskets scored", "value": f"{t['n']:,}"},
                        {"label": "Complement cases", "value": f"{t['cross_share']:.1%}"},
                        {"label": "Best model", "value": best, "hint": f"hit@10 {best_hit:.1%}"},
                        {
                            "label": "Items with a complement",
                            "value": f"{meta.get('items_with_neighbors', 0):,}",
                            "hint": f"{meta.get('items_with_direct', 0):,} from attested pairs alone",
                        },
                    ],
                }
            ],
        },
        {
            "id": "complement_scope",
            "title": "As served: other product types only",
            "text": (
                "Items of a product type already in the cart are not eligible, exactly as on the "
                "product page, the cart and the checkout. Scored on the complement cases."
            ),
            "blocks": [
                _table(
                    test,
                    "complement",
                    "cross",
                    "Test period. Hit@10 with a 95% bootstrap interval. 'Carts answered' is the share of "
                    "carts for which the model had any evidence at all.",
                )
            ],
        },
        {
            "id": "open_scope",
            "title": "Without the product-type rule",
            "text": (
                "Every item outside the cart is eligible and every basket counts. This is the easier "
                "reading for similarity models: a second item of the same type is often the answer."
            ),
            "blocks": [_table(test, "open", "all", "Test period, all baskets, no eligibility rule.")],
        },
        {
            "id": "bundles",
            "title": "Bundles",
            "text": (
                "For each test basket an anchor is drawn from the basket and a bundle is built with the "
                f"storefront's rule: up to {rule['max_addons']} add-ons of distinct product types, "
                f"together costing at most {rule['price_ceiling']:g} times the anchor. A bundle is a hit "
                "when one of its add-ons was bought in that basket. Bundle discounts are demo pricing and "
                "play no part here.\n\n"
                "The price ceiling is a merchandising rule, not an accuracy rule: it keeps a bundle from "
                "turning into a second large purchase, and it costs hits, as the rows without it show."
            ),
            "blocks": [
                {
                    "type": "table",
                    "columns": [
                        {"key": "model", "label": "Neighbours from", "format": "text"},
                        {"key": "rule", "label": "Rule", "format": "text"},
                        {
                            "key": "offered",
                            "label": "Anchors with a bundle",
                            "format": "percent",
                            "align": "right",
                        },
                        {"key": "hit", "label": "Hit, all anchors", "format": "ci", "align": "right"},
                        {
                            "key": "hit_offered",
                            "label": "Hit, when offered",
                            "format": "number",
                            "align": "right",
                        },
                        {"key": "addons", "label": "Add-ons", "format": "number", "align": "right"},
                        {
                            "key": "ratio",
                            "label": "Add-on price / anchor (median)",
                            "format": "number",
                            "align": "right",
                        },
                    ],
                    "rows": bundle_rows,
                }
            ],
        },
        {
            "id": "tuning",
            "title": "How the complement model was chosen",
            "text": (
                f"{len(trials)} settings were fitted on the training period and scored on validation "
                f"baskets ({result['tasks']['val']['n']:,} tasks). The best one (trial "
                f"{best_trial['trial']}) was refitted on training plus validation; that model produced "
                "the test rows above and is the one the store serves.\n\n"
                "Read the weights before crediting the embedding: when the best setting puts nearly all "
                "weight on attested pairs, the embedding only fills in for items that have no attested "
                "pair, which shows as more carts answered, not as a higher hit rate."
            ),
            "blocks": [
                {
                    "type": "table",
                    "columns": [
                        {"key": "trial", "label": "Trial", "format": "integer"},
                        {
                            "key": "value",
                            "label": "NDCG@10 (validation)",
                            "format": "number",
                            "align": "right",
                        },
                        {
                            "key": "blend",
                            "label": "Weight of attested pairs",
                            "format": "number",
                            "align": "right",
                        },
                        {"key": "dim", "label": "Embedding size", "format": "integer", "align": "right"},
                        {
                            "key": "min_support",
                            "label": "Minimum support",
                            "format": "integer",
                            "align": "right",
                        },
                        {
                            "key": "history",
                            "label": "Share from whole histories",
                            "format": "number",
                            "align": "right",
                        },
                        {"key": "alpha", "label": "Support exponent", "format": "number", "align": "right"},
                        {"key": "shift", "label": "PMI shift", "format": "number", "align": "right"},
                    ],
                    "rows": [{"trial": h["trial"], "value": h["value"], **h["params"]} for h in trials],
                }
            ],
        },
        {
            "id": "limits",
            "title": "Limits",
            "text": "",
            "blocks": [
                {
                    "type": "note",
                    "tone": "info",
                    "text": (
                        "A basket here is a set of reviews written on one day, not an order. Each shopper "
                        "and item pair appears once in the data, so repeat purchases are invisible and a "
                        "buy-it-again baseline cannot be measured. An external check against hand-labelled "
                        "bundle sets has not been run."
                    ),
                },
                *(
                    [
                        {
                            "type": "note",
                            "tone": "warning",
                            "text": "Not measured because the model is not fitted yet: "
                            + ", ".join(missing)
                            + ".",
                        }
                    ]
                    if missing
                    else []
                ),
            ],
        },
    ]
    return {
        "kind": "complements",
        "generated_at": result["generated_at"],
        "data": {
            "title": "Complements and bundles",
            "summary": summary,
            "badges": [{"label": f"dataset {result['dataset_version']}", "tone": "neutral"}],
            "sections": sections,
        },
    }


def write(result: dict[str, Any]) -> tuple[Path, Path]:
    runner.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    runner.LAB_DIR.mkdir(parents=True, exist_ok=True)
    raw = runner.EVAL_DIR / "complements.json"
    raw.write_text(json.dumps(result, indent=2, default=float))
    doc = runner.LAB_DIR / "complements.json"
    doc.write_text(json.dumps(lab_doc(result), indent=2, default=float))
    return raw, doc
