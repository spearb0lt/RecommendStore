"""Cold-start evaluation: shoppers nobody has seen before, and items nobody has bought yet.

New users
    Users with no interaction before the test period. Their first `max(shots)` test-period events
    are set aside as "what they do first"; everything after is the target. A model is then asked to
    rank with the first 0, 1, 2, ... of those events as the history. The targets are the same at every
    step, so the curve shows one thing only: what each extra event is worth to the model. This is the
    reason every model here scores from a history and not from a user id.

New items
    Items with no interaction before the test period. Among them only, which does a warm user pick?
    Ranking is restricted to the new items, so a model with no information about them ranks them at
    random (ties are broken by a random permutation, never by item index).

Both use the models that are served (fitted on train plus validation) and read the test period.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from reco.data.store import TEST, Dataset, Histories
from reco.eval import metrics as M
from reco.eval import runner
from reco.models.base import HistoryBatch, Recommender


def period_events(ds: Dataset, split: int) -> Histories:
    """Each user's events inside one period, in time order."""
    m = ds.split == split
    u, i, t = ds.user[m], ds.item[m], ds.ts[m]
    order = np.lexsort((i, t, u))
    u, i, t = u[order], i[order], t[order]
    indptr = np.zeros(ds.n_users + 1, dtype=np.int64)
    np.add.at(indptr, u + 1, 1)
    np.cumsum(indptr, out=indptr)
    return Histories(indptr=indptr, items=i.astype(np.int32), ts=t.astype(np.int64))


def _top_k_random_ties(scores: np.ndarray, k: int, tie: np.ndarray) -> np.ndarray:
    """Top k per row, ties broken by the fixed random order `tie` (a permutation rank per column)."""
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    # argpartition picks arbitrarily among ties at the boundary; widen the cut to every tied column
    kth = np.take_along_axis(scores, part, axis=1).min(axis=1, keepdims=True)
    out = np.empty((scores.shape[0], k), dtype=np.int64)
    for row in range(scores.shape[0]):
        cand = np.flatnonzero(scores[row] >= kth[row, 0])
        order = np.lexsort((tie[cand], -scores[row, cand]))[:k]
        out[row] = cand[order]
    return out


def new_user_sets(
    ds: Dataset, split: int = TEST, n_first: int = 5, max_users: int | None = 20_000, seed: int = 0
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Users unseen before `split` with more than `n_first` events in it: (users, first events, targets)."""
    before = ds.histories(split - 1).lengths()
    inside = period_events(ds, split)
    users = np.flatnonzero((before == 0) & (inside.lengths() > n_first))
    first: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    keep: list[int] = []
    for u in users:
        events = inside.of(int(u))
        head = events[:n_first]
        tail = np.setdiff1d(events[n_first:], head)
        if len(tail):
            keep.append(int(u))
            first.append(head.astype(np.int32))
            targets.append(tail.astype(np.int64))
    idx = np.arange(len(keep))
    if max_users is not None and len(idx) > max_users:
        idx = np.sort(np.random.default_rng(seed).choice(idx, max_users, replace=False))
    return np.asarray(keep, dtype=np.int64)[idx], [first[i] for i in idx], [targets[i] for i in idx]


def new_user_curve(
    model: Recommender,
    ds: Dataset,
    first: list[np.ndarray],
    targets: list[np.ndarray],
    shots: tuple[int, ...] = (0, 1, 2, 3, 5),
    k: int = 10,
    split: int = TEST,
    batch_size: int = 1024,
) -> list[dict[str, Any]]:
    """NDCG, recall and hit rate at k for each history length in `shots`."""
    now_ms = ds.cut_ts(split - 1)
    n_rel = np.fromiter((len(t) for t in targets), dtype=np.int64, count=len(targets))
    rows: list[dict[str, Any]] = []
    for s in shots:
        if s == 0 and model.uses_history:
            rows.append({"shots": 0, "n_users": len(first), "ndcg": None, "recall": None, "hitrate": None})
            continue
        hits = np.zeros((len(first), k), dtype=bool)
        for start in range(0, len(first), batch_size):
            chunk = range(start, min(start + batch_size, len(first)))
            batch = HistoryBatch(items=[first[i][:s] for i in chunk], now_ms=now_ms)
            scores = np.array(model.score(batch), dtype=np.float32, copy=True)
            for row, i in enumerate(chunk):
                scores[row, first[i]] = -np.inf  # nothing from the set-aside events is recommended back
            part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            vals = np.take_along_axis(scores, part, axis=1)
            top = np.take_along_axis(part, np.lexsort((part, -vals), axis=1), axis=1)
            for row, i in enumerate(chunk):
                hits[i] = np.isin(top[row], targets[i])
        rows.append(
            {
                "shots": int(s),
                "n_users": len(first),
                "ndcg": float(M.ndcg_at_k(hits, n_rel, k).mean()) if len(first) else None,
                "recall": float(M.recall_at_k(hits, n_rel, k).mean()) if len(first) else None,
                "hitrate": float(M.hitrate_at_k(hits, k).mean()) if len(first) else None,
            }
        )
    return rows


def new_item_recall(
    model: Recommender,
    ds: Dataset,
    split: int = TEST,
    ks: tuple[int, ...] = (10, 50),
    max_users: int | None = 20_000,
    max_history: int = 200,
    batch_size: int = 1024,
    seed: int = 0,
) -> dict[str, Any]:
    """Recall of new items when only new items are ranked, against the level of a random order.

    Also `share_of_top@k`: how much of the model's own top k over the whole catalog is new items,
    next to their share of the catalog. A model can order the new items well and still never show
    one, when everything it has seen sold outranks them. Items the model has no opinion on (a score
    at or below the row's median) do not count as listed.
    """
    cold = np.flatnonzero(ds.item_counts(split - 1) == 0)
    is_cold = np.zeros(ds.n_items, dtype=bool)
    is_cold[cold] = True
    searches = type(model).score_among is not Recommender.score_among
    hist = ds.histories(split - 1)
    targets = ds.targets(split)[:, cold].tocsr()
    n_rel_all = np.asarray(targets.sum(axis=1)).ravel().astype(np.int64)
    users = np.flatnonzero((n_rel_all > 0) & (hist.lengths() > 0))
    rng = np.random.default_rng(seed)
    if max_users is not None and len(users) > max_users:
        users = np.sort(rng.choice(users, max_users, replace=False))
    out: dict[str, Any] = {"n_users": len(users), "n_new_items": len(cold)}
    if len(users) == 0 or len(cold) == 0:
        return out
    tie = rng.permutation(len(cold))
    kmax = min(max(ks), len(cold))
    hits = np.zeros((len(users), kmax), dtype=bool)
    new_in_top = np.zeros(len(users), dtype=np.int64)
    now_ms = ds.cut_ts(split - 1)
    for start in range(0, len(users), batch_size):
        chunk = users[start : start + batch_size]
        batch = HistoryBatch.from_histories(hist, chunk, max_len=max_history, now_ms=now_ms)
        full = np.asarray(model.score(batch), dtype=np.float32)
        full = np.where(np.isfinite(full), full, -1e30)
        own = np.argpartition(-full, kmax - 1, axis=1)[:, :kmax]
        # A model that scores a few hundred items and leaves the rest at one value has no 50th
        # item: the cut then falls among equals, and what fills the list is not a recommendation.
        # Counted are the items scored above the row's median, the value of "no opinion" there.
        listed = np.take_along_axis(full, own, axis=1) > np.median(full, axis=1, keepdims=True)
        new_in_top[start : start + len(chunk)] = (is_cold[own] & listed).sum(axis=1)
        scores = np.asarray(model.score_among(batch, cold), dtype=np.float32) if searches else full[:, cold]
        scores = np.where(np.isfinite(scores), scores, -1e30)
        top = _top_k_random_ties(scores, kmax, tie)
        rows = np.repeat(np.arange(len(chunk)), kmax)
        hits[start : start + len(chunk)] = (
            np.asarray(targets[chunk][rows, top.ravel()]).reshape(len(chunk), kmax) > 0
        )
    n_rel = n_rel_all[users]
    for k in ks:
        kk = min(k, kmax)
        out[f"recall@{k}"] = float(M.recall_at_k(hits, n_rel, kk).mean())
        out[f"random_recall@{k}"] = float(np.minimum(kk / len(cold), 1.0))
    out[f"ndcg@{ks[0]}"] = float(M.ndcg_at_k(hits, n_rel, min(ks[0], kmax)).mean())
    out[f"share_of_top@{kmax}"] = float(new_in_top.mean() / kmax)
    out["share_of_catalog"] = float(len(cold) / ds.n_items)
    out["searched_among_new_items"] = bool(searches)
    return out


# --------------------------------------------------------------------------------------
# all served models, and the Lab document
# --------------------------------------------------------------------------------------


def left_out(info: dict[str, Any], known: set[str]) -> str | None:
    """Why a saved model is not part of this evaluation, or None when it is."""
    meta = info.get("meta") or {}
    if meta.get("simulated") or meta.get("trained_on") == "simulated":
        return "trained on simulated logs, so it is not scored on the real test period"
    if info.get("class") == "PrecomputedItemToItem" and meta.get("source") in known:
        return f"a precomputed neighbour table of {meta['source']}, which is scored itself"
    return None


def _served(names: list[str] | None = None) -> tuple[list[str], dict[str, str]]:
    """Saved models to score and the ones left out with the reason. A model named explicitly is scored."""
    found = sorted(p.parent.name for p in runner.MODEL_DIR.glob("*/model.json"))
    if names is not None:
        return [n for n in found if n in names], {}
    keep: list[str] = []
    skipped: dict[str, str] = {}
    for n in found:
        info = json.loads((runner.MODEL_DIR / n / "model.json").read_text(encoding="utf-8"))
        why = left_out(info, set(found))
        if why is None:
            keep.append(n)
        else:
            skipped[n] = why
    return keep, skipped


def _same_run(saved: dict[str, Any], header: dict[str, Any]) -> bool:
    return all(saved.get(k) == v for k, v in header.items())


def run(
    ds: Dataset,
    names: list[str] | None = None,
    shots: tuple[int, ...] = (0, 1, 2, 3, 5),
    max_users: int | None = 20_000,
    seed: int = 0,
    resume: bool = False,
) -> dict[str, Any]:
    """Score every served model. The file is rewritten after each model, so a run that stops keeps
    what it finished; `resume` then takes those models from the file when it describes the same run
    (dataset, history lengths, user sample, seed) and scores only the rest.

    With `resume` and `names`, the named models are added to the file: the rows of the other models
    and the list of models left out stay as they were. Without `resume` the file is replaced."""
    from reco.models import load_model

    users, first, targets = new_user_sets(ds, TEST, n_first=max(shots), max_users=max_users, seed=seed)
    loaded: dict[str, Recommender] = {}

    def get(name: str) -> Recommender | None:
        if name not in loaded and (runner.MODEL_DIR / name / "model.json").is_file():
            loaded[name] = load_model(runner.MODEL_DIR / name)
        return loaded.get(name)

    todo, skipped = _served(names)
    header = {
        "dataset_version": ds.version,
        "shots": list(shots),
        "n_new_users": len(users),
        "max_users": max_users,
        "seed": seed,
    }
    path = runner.EVAL_DIR / "coldstart.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    others: dict[str, Any] = {}  # rows of models this call was not asked for; kept when adding to a file
    if resume and path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if _same_run(saved, header):
            results = {n: r for n, r in saved.get("models", {}).items() if n in todo}
            if results:
                runner._log(f"cold start: {len(results)} models taken from {path.name}: {', '.join(results)}")
            if names is not None:
                others = {n: r for n, r in saved.get("models", {}).items() if n not in todo}
                skipped = {n: why for n, why in (saved.get("skipped") or {}).items() if n not in todo}
                if others:
                    runner._log(f"cold start: {len(others)} other models stay in {path.name}")
        else:
            runner._log(f"cold start: {path.name} describes another run; starting again")

    def save(complete: bool) -> dict[str, Any]:
        out = {
            **header,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "complete": complete,
            "skipped": skipped,
            "models": dict(sorted({**others, **{n: results[n] for n in todo if n in results}}.items())),
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
        tmp.replace(path)
        return out

    for name, why in skipped.items():
        if names is None:
            runner._log(f"cold start {name}: left out ({why})")
    for name in todo:
        if name in results:
            continue
        t0 = time.time()
        model = get(name)
        assert model is not None
        if hasattr(model, "bind"):
            model.bind(get)  # the ranker looks its retrievers up in the same place
        results[name] = {
            "family": model.family,
            "new_users": new_user_curve(model, ds, first, targets, shots=shots),
            "new_items": new_item_recall(model, ds, max_users=max_users, seed=seed),
        }
        curve = results[name]["new_users"]
        runner._log(
            f"cold start {name}: new users ndcg@10 "
            + ", ".join(f"{r['shots']}:{r['ndcg']:.4f}" for r in curve if r["ndcg"] is not None)
            + f"; new items recall@10 {results[name]['new_items'].get('recall@10', float('nan')):.4f} "
            f"({time.time() - t0:.0f}s)"
        )
        if not hasattr(model, "bind") and name not in ("text_emb",):
            loaded.pop(name, None)  # keep memory flat; the ranker reloads what it needs
        save(complete=False)
    return save(complete=True)


def lab_doc(result: dict[str, Any]) -> dict[str, Any]:
    models = result["models"]
    shots = result["shots"]
    last = shots[-1]

    def at(name: str, s: int, key: str = "ndcg") -> float | None:
        return next((r[key] for r in models[name]["new_users"] if r["shots"] == s), None)

    by_last = sorted(models, key=lambda n: -(at(n, last) or 0.0))
    shown = by_last[:8]
    series = [{"name": n, "points": [[s, at(n, s)] for s in shots if at(n, s) is not None]} for n in shown]
    user_rows = [
        {"model": n, "family": models[n]["family"], **{f"s{s}": at(n, s) for s in shots}} for n in by_last
    ]
    item_rows = sorted(
        (
            {
                "model": n,
                "family": m["family"],
                "recall10": m["new_items"].get("recall@10"),
                "recall50": m["new_items"].get("recall@50"),
                "ndcg10": m["new_items"].get("ndcg@10"),
                "own_top": next(
                    (v for k, v in m["new_items"].items() if k.startswith("share_of_top@")), None
                ),
            }
            for n, m in models.items()
        ),
        key=lambda r: -(r["recall10"] or 0.0),
    )
    any_items = next(iter(models.values()))["new_items"] if models else {}
    random10 = any_items.get("random_recall@10")
    catalog_share = any_items.get("share_of_catalog")
    top_k = next((k.split("@")[1] for k in any_items if k.startswith("share_of_top@")), "50")
    searching = sorted(n for n, m in models.items() if m["new_items"].get("searched_among_new_items"))
    best_user = by_last[0] if by_last else "n/a"
    best_item = item_rows[0]["model"] if item_rows else "n/a"
    skipped = result.get("skipped") or {}
    left_out_note = (
        " Not in the tables: " + "; ".join(f"{n} ({why})" for n, why in sorted(skipped.items())) + "."
        if skipped
        else ""
    )
    return {
        "kind": "cold_start",
        "generated_at": result["generated_at"],
        "data": {
            "title": "Cold start",
            "summary": (
                f"With {last} items of history the best model for a brand-new shopper is {best_user}; "
                f"among items nobody has bought yet, {best_item} finds the most."
            ),
            "badges": [{"label": f"dataset {result['dataset_version']}", "tone": "neutral"}],
            "sections": [
                {
                    "id": "new_users",
                    "title": "New shoppers: what each click is worth",
                    "text": (
                        f"{result['n_new_users']:,} users who first appear in the test period. Their first "
                        f"{last} events are set aside; the targets are everything they did afterwards and are "
                        "the same at every step. A model then ranks the full catalog knowing the first 0, 1, 2, "
                        "... of those events.\n\nModels that need a history have no value at zero: the store "
                        "falls back to the trending list there."
                    ),
                    "blocks": [
                        {
                            "type": "line",
                            "title": "NDCG@10 by number of items seen",
                            "x_label": "Items in the history",
                            "y_label": "NDCG@10",
                            "series": series,
                        },
                        {
                            "type": "table",
                            "columns": [
                                {"key": "model", "label": "Model", "format": "text"},
                                {"key": "family", "label": "Family", "format": "text"},
                                *[
                                    {
                                        "key": f"s{s}",
                                        "label": f"{s} seen",
                                        "format": "number",
                                        "align": "right",
                                    }
                                    for s in shots
                                ],
                            ],
                            "rows": user_rows,
                            "caption": (
                                "NDCG@10 over the full catalog. Empty cells: the model cannot score "
                                "without a history." + left_out_note
                            ),
                        },
                    ],
                },
                {
                    "id": "new_items",
                    "title": "New items: can a model rank what nobody has bought?",
                    "text": (
                        f"{any_items.get('n_new_items', 0):,} items have no interaction before the test period. "
                        f"For {any_items.get('n_users', 0):,} existing shoppers who picked at least one of them, "
                        "each model ranks the new items only. A model that knows nothing about them lands on the "
                        "random level, because ties are broken at random.\n\nThe last column asks a second "
                        f"question: of the {top_k} items the model puts first over the whole catalog, how many "
                        "are new? A model can order the new items well and still never show one."
                        + (
                            f"\n\n{', '.join(searching)}: a model that searches for its best items instead of "
                            "scoring all of them is searched among the new items only for the recall columns, "
                            "and over the whole catalog for the last one."
                            if searching
                            else ""
                        )
                    ),
                    "blocks": [
                        {
                            "type": "bar",
                            "title": "Recall@10 among new items",
                            "y_label": "Recall@10",
                            "categories": [r["model"] for r in item_rows],
                            "series": [
                                {"name": "Recall@10", "values": [r["recall10"] or 0.0 for r in item_rows]}
                            ],
                            "horizontal": True,
                        },
                        {
                            "type": "table",
                            "columns": [
                                {"key": "model", "label": "Model", "format": "text"},
                                {"key": "family", "label": "Family", "format": "text"},
                                {
                                    "key": "recall10",
                                    "label": "Recall@10",
                                    "format": "number",
                                    "align": "right",
                                },
                                {
                                    "key": "recall50",
                                    "label": "Recall@50",
                                    "format": "number",
                                    "align": "right",
                                },
                                {"key": "ndcg10", "label": "NDCG@10", "format": "number", "align": "right"},
                                {
                                    "key": "own_top",
                                    "label": f"New items in its own top {top_k}",
                                    "format": "percent",
                                    "align": "right",
                                },
                            ],
                            "rows": item_rows,
                            "caption": (
                                (
                                    f"Random order gives recall@10 of {random10:.4f}."
                                    if random10 is not None
                                    else ""
                                )
                                + (
                                    f" New items are {catalog_share:.1%} of the catalog."
                                    if catalog_share is not None
                                    else ""
                                )
                            ).strip(),
                        },
                    ],
                },
            ],
        },
    }


def write(result: dict[str, Any]) -> Path:
    runner.LAB_DIR.mkdir(parents=True, exist_ok=True)
    path = runner.LAB_DIR / "cold_start.json"
    path.write_text(json.dumps(lab_doc(result), indent=2, default=float))
    return path
