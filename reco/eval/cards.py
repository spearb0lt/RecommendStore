"""Model cards: one section per model, assembled from what the runs saved.

Nothing here is typed in by hand except the "use it for / watch out for" notes: the numbers come from
the result files under `artifacts/eval`, the settings from `configs/models`, and the description and
paper from the saved model. A model without a test row has no card.

The notes say what a model is and where it fails by construction. They state no ranking and no
score: how a model stands against the models it is read against (`PEERS`) and on new items
(`NEW_ITEM_MODELS`) is written from the saved rows each time the cards are built, so a new
tuning run cannot leave a false sentence behind.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from reco import config
from reco.eval import runner

# What each model is good for and where it fails. Kept short and specific to this store.
NOTES: dict[str, tuple[str, str]] = {
    "random": (
        "The floor for every metric, and a logging policy with full support for off-policy evaluation.",
        "Not a recommender. Its accuracy is the chance level of the catalog.",
    ),
    "popular": (
        "A fallback when nothing is known about the shopper.",
        "The same list for everyone; it concentrates exposure on a few items and never shows the tail.",
    ),
    "trending": (
        "The default fallback and the home page's trending rail.",
        "Follows demand shifts by construction, which is why it is strong on a temporal split; it is "
        "not personalised.",
    ),
    "category_popular": (
        "Cheap personalisation for short histories.",
        "Only as fine as the category tree; it cannot rank inside a category beyond popularity.",
    ),
    "category_affinity": (
        "The new-and-noteworthy rail: it can rank items nobody has bought yet.",
        "Ignores popularity on purpose, so its accuracy on the standard metrics is low. Its scores tie "
        "by the thousand inside a category; the evaluator orders ties by a fixed key that is unrelated "
        "to popularity, so this row measures the category match alone, and the low coverage is that "
        "fixed key choosing the same items for everyone (the store samples among them instead).",
    ),
    "itemknn": (
        "A transparent item-to-item baseline and a retriever in the hybrid pipeline.",
        "Needs co-occurrence, so it is blind to cold items and weak for very short histories.",
    ),
    "rp3beta": (
        "An item-to-item retriever from random walks on the purchase graph; the backbone of the "
        "hybrid pipeline.",
        "Blind to cold items; the popularity penalty trades head accuracy for coverage.",
    ),
    "ease": (
        "A strong linear retriever with a closed-form fit.",
        "Fitted on the 16,000 most-interacted items only (memory), so its coverage is low and the tail "
        "is never recommended by it.",
    ),
    "copurchase": (
        "Complements: bundles, 'goes well with' and cart completion.",
        "Measures same-basket lift, not substitutability; sparse for items bought alone.",
    ),
    "als": (
        "A latent-factor retriever that adds candidates the item-to-item models miss.",
        "Popularity-heavy with these settings: it recommends a small part of the catalog (coverage "
        "in the table).",
    ),
    "bpr": (
        "A pairwise-ranking embedding retriever.",
        "A mean-pooled history loses the order of the purchases.",
    ),
    "lightgcn": (
        "Graph-smoothed item embeddings that work for any history (no user-id embeddings).",
        "Propagation is expensive to train; whether it pays over plain embeddings is the comparison "
        "in this card.",
    ),
    "multvae": (
        "A non-linear autoencoder retriever served as one ONNX forward pass.",
        "Input and output layers grow with the catalog; cold items cannot be scored.",
    ),
    "gru4rec": (
        "A recurrent next-item model; a retriever for 'next you might need'.",
        "Trained here with full cross-entropy on whole histories, not with the sampled losses and "
        "session-parallel batches of the official code. Where the comparison with the official "
        "implementation has been run (`reco train check-gru4rec`) its table is in this card; "
        "without it, do not quote the row as GRU4Rec.",
    ),
    "sasrec": (
        "The main sequential retriever: next-item prediction with a causal Transformer.",
        "Cross-entropy over the whole catalog is the memory limit on a 4 GB GPU; cold items cannot be "
        "scored.",
    ),
    "sasrec_sampled": (
        "SASRec with a sampled softmax, to show what sampling costs against the full softmax.",
        "Uniform negatives make the loss easy; what that costs against the full softmax is the "
        "comparison in this card. Its validation curve is noisy: with the same settings and seed, runs "
        "on two machines stopped at different epochs and ended on different scores, so one run of "
        "this model says less than one run of the others.",
    ),
    "sasrec_gbce": (
        "SASRec with the gBCE loss of gSASRec, the calibrated alternative to sampled softmax.",
        "Converges slowly with many negatives; how it stands against full cross-entropy at this "
        "budget is the comparison in this card.",
    ),
    "hstu": (
        "The comparison with SASRec at equal size: the same inputs, loss and budget, HSTU layers.",
        "The layer only: no time-aware attention bias (histories here carry no timestamps), no "
        "action tokens and none of the paper's scale; it says nothing about HSTU at industrial size.",
    ),
    "twotower": (
        "Retrieval with content features in the item tower, so new items get a usable vector.",
        "In-batch negatives need the logQ correction to avoid punishing popular items; the "
        "temperature matters a lot.",
    ),
    "semantic_ids": (
        "Generative retrieval: a retriever that writes the next item's content codes, so an item "
        "nobody has bought can still be generated.",
        "Returns only the 100 items its beam search reached, so most of the catalog has no score; a "
        "search costs tens of milliseconds on a CPU against one for the other sequence models; one "
        "trial stopped on its time budget, so the row is a lower bound for a longer run. Ordering "
        "the new items when asked and offering one unasked are two things; both are in the "
        "new-items line of this card.",
    ),
    "text_emb": (
        "Content-only similarity: works for items with no interactions at all.",
        "Uses no behaviour, so it finds look-alikes, not what people actually buy next.",
    ),
    "image_emb": (
        "Visual similarity for 'similar items', and a cold-start signal.",
        "Looks, not function: visually similar items can be unrelated products.",
    ),
    "ltr": (
        "The ranking stage of the main pipeline: it re-scores the merged candidates of all retrievers.",
        "It can only reorder what the retrievers found. Its validation row is scored on held-out "
        "users of the label period and is not comparable with the other models' validation rows.",
    ),
    "ltr_lite": (
        "The ranking stage of the compact pipeline, for a host that cannot hold the neural retrievers: "
        "it re-scores the candidates of seven classical retrievers and reads no text vectors.",
        "Its candidate lists come from the classical retrievers only; what that costs against the "
        "full ranker is the comparison in this card. Its validation row is scored on held-out users "
        "of the label period and is not comparable with the other models' validation rows.",
    ),
}

# The models a card is read against. The sentence is written from the saved test rows.
PEERS: dict[str, tuple[str, ...]] = {
    "trending": ("popular",),
    "rp3beta": ("itemknn", "ease", "copurchase", "als"),
    "bpr": ("itemknn", "rp3beta", "copurchase"),
    "lightgcn": ("bpr", "als"),
    "multvae": ("ease",),
    "gru4rec": ("sasrec",),
    "sasrec_sampled": ("sasrec",),
    "sasrec_gbce": ("sasrec",),
    "hstu": ("sasrec",),
    "semantic_ids": ("sasrec",),
    "ltr_lite": ("ltr",),
}

# The models whose notes speak of new items; their card quotes the cold-start study.
NEW_ITEM_MODELS = ("category_affinity", "twotower", "semantic_ids", "text_emb", "image_emb")

SERVING = {
    "baseline": "A stored score per item; no per-request computation.",
    "item-item": "One sparse row lookup per history item, summed.",
    "latent": "One small matrix product against the item embeddings.",
    "graph": "One small matrix product against the item embeddings.",
    "content": "One small matrix product against the item embeddings.",
    "sequential": "One ONNX Runtime forward pass on CPU, then a matrix product.",
    "autoencoder": "One ONNX Runtime forward pass on CPU.",
    "two-tower": "One ONNX Runtime forward pass on CPU, then a matrix product.",
    "ranker": "The retrievers' lists, then one LightGBM prediction over a few hundred rows.",
    "generative": "One ONNX Runtime encoder pass and four decoder passes of a beam search on CPU.",
}

_SHOWN = (
    ("ndcg@10", "NDCG@10"),
    ("recall@10", "Recall@10"),
    ("hitrate@10", "HitRate@10"),
    ("recall@50", "Recall@50"),
    ("coverage@10", "Coverage@10"),
    ("novelty@10", "Novelty@10"),
    ("diversity@10", "Diversity@10"),
)


def _load(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.is_file() else None


def _size_mb(path: Path) -> float | None:
    if not path.is_dir():
        return None
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def _fmt_params(params: dict[str, Any]) -> str:
    def one(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:.4g}"
        if isinstance(v, list):
            return f"[{len(v)} entries]" if len(v) > 4 else str(v)
        return str(v)

    return ", ".join(f"{k}={one(v)}" for k, v in params.items() if not isinstance(v, dict)) or "none"


def against_peers(name: str, test: dict[str, Any]) -> str:
    """How the model's test NDCG@10 stands against the models its card is read against.

    Only rows of the same number of test users are compared (the evaluator draws the users with
    a fixed seed, so equal counts are the same users). "Overlap" is said of the two 95%
    intervals and of nothing else: it is not a paired test.
    """
    mine = test.get("metrics", {}).get("ndcg@10")
    if not mine:
        return ""
    parts = []
    for peer in PEERS.get(name, ()):
        other = _load(runner.EVAL_DIR / "test" / f"{peer}.json")
        if other is None or other.get("n_users") != test.get("n_users"):
            continue
        theirs = other.get("metrics", {}).get("ndcg@10")
        if not theirs:
            continue
        if mine["ci_low"] > theirs["ci_high"]:
            verdict = "ahead, the intervals do not overlap"
        elif mine["ci_high"] < theirs["ci_low"]:
            verdict = "behind, the intervals do not overlap"
        else:
            verdict = "the intervals overlap"
        parts.append(f"{theirs['value']:.4f} for `{peer}` ({verdict})")
    if not parts:
        return ""
    return f"Measured: test NDCG@10 {mine['value']:.4f} against {'; '.join(parts)}."


def on_new_items(name: str) -> str:
    """The model's row of the cold-start study (`reco eval cold-start`), when it has one."""
    if name not in NEW_ITEM_MODELS:
        return ""
    study = _load(runner.EVAL_DIR / "coldstart.json")
    rows = {
        n: m["new_items"]
        for n, m in ((study or {}).get("models") or {}).items()
        if (m.get("new_items") or {}).get("recall@10") is not None
    }
    row = rows.get(name)
    if row is None:
        return ""
    order = sorted(rows, key=lambda n: -rows[n]["recall@10"])
    rank = order.index(name) + 1
    place = f"the highest of {len(order)} models" if rank == 1 else f"place {rank} of {len(order)} models"
    aside = f"a random order gives {row['random_recall@10']:.4f}"
    if rank > 1:
        aside = f"`{order[0]}` leads with {rows[order[0]]['recall@10']:.4f}; {aside}"
    text = (
        f"New items (cold-start study, {row['n_users']:,} users, {row['n_new_items']:,} items with no "
        f"sale before the test period): recall@10 {row['recall@10']:.4f} when only the new items are "
        f"ranked, {place} ({aside})."
    )
    share = next(((k.split("@")[1], v) for k, v in row.items() if k.startswith("share_of_top@")), None)
    if share is not None and row.get("share_of_catalog") is not None:
        text += (
            f" Of its own top {share[0]} over the whole catalog, {share[1] * 100:.2g}% are new items; "
            f"they are {row['share_of_catalog'] * 100:.2g}% of the catalog."
        )
    return text


def _reference_check(name: str) -> list[dict[str, Any]]:
    """For GRU4Rec: the comparison with the official implementation, when it has been run
    (`reco train check-gru4rec`, reco/train/official_gru4rec.py)."""
    if name != "gru4rec":
        return []
    check = _load(runner.EVAL_DIR / "checks" / "gru4rec_official.json")
    if check is None:
        return []
    rows = [
        {
            "model": label,
            "ndcg": check[key]["metrics"].get("ndcg@10"),
            "recall": check[key]["metrics"].get("recall@10"),
            "users": check[key]["n_users"],
        }
        for key, label in (
            ("ours_test", "This project's GRU4Rec (served)"),
            ("official_test", f"Official GRU4Rec, settings {check.get('chosen', '')}"),
        )
    ]
    tried = ", ".join(
        f"{t['paramfile']} (validation NDCG@10 {t['val']['metrics']['ndcg@10']['value']:.4f})"
        for t in check.get("tried", [])
    )
    return [
        {
            "type": "table",
            "title": "Checked against the official implementation (test)",
            "columns": [
                {"key": "model", "label": "Model", "format": "text"},
                {"key": "ndcg", "label": "NDCG@10", "format": "ci", "align": "right"},
                {"key": "recall", "label": "Recall@10", "format": "ci", "align": "right"},
                {"key": "users", "label": "Users", "format": "integer", "align": "right"},
            ],
            "rows": rows,
            "caption": " ".join(
                part
                for part in (
                    f"Same interactions, same users, same evaluator. Result: {check.get('verdict', 'n/a')}.",
                    f"Official settings tried: {tried}.",
                    check.get("caveat", ""),
                    check.get("ours_note", ""),
                    f"Official code: {check.get('official_repo', '')} (not part of this repository).",
                )
                if part
            ),
        }
    ]


def card(name: str) -> dict[str, Any] | None:
    """One section of the Lab document, or None when the model has not been evaluated."""
    test = _load(runner.EVAL_DIR / "test" / f"{name}.json")
    if test is None:
        return None
    val = _load(runner.EVAL_DIR / "val" / f"{name}.json")
    saved = _load(runner.MODEL_DIR / name / "model.json") or {}
    meta = saved.get("meta", {})
    cfg_path = config.CONFIGS / "models" / f"{name}.yaml"
    cfg = yaml.safe_load(cfg_path.read_text()) if cfg_path.is_file() else {}
    family = test.get("family", saved.get("family", ""))
    use, caveat = NOTES.get(name, ("", ""))
    size = _size_mb(runner.MODEL_DIR / name)

    rows = []
    for key, label in _SHOWN:
        if key not in test["metrics"]:
            continue
        rows.append(
            {"metric": label, "val": (val or {}).get("metrics", {}).get(key), "test": test["metrics"][key]}
        )
    trials = cfg.get("trials")
    tuning = (
        f"{trials} trial(s), selected by {cfg.get('selected_by', 'NDCG@10 on validation')}"
        if trials
        else "not tuned (no parameters to search)"
    )
    kv = [
        ["Family", family],
        ["What it is", meta.get("description") or "n/a"],
        ["Reference", meta.get("paper") or "n/a"],
        [
            "Trained on",
            f"{test.get('trained_on', 'amazon_reviews')}, train + validation periods (the test row)",
        ],
        ["Tuning", tuning],
        ["Settings", _fmt_params(cfg.get("params") or test.get("params") or {})],
        ["Serving cost", SERVING.get(family, "n/a")],
        ["Artifact size", f"{size:.1f} MB" if size is not None else "not saved"],
        [
            "Scored on",
            f"{test['n_users']:,} test users" + (f", {val['n_users']:,} validation users" if val else ""),
        ],
    ]
    if test.get("notes"):
        kv.append(["Run notes", test["notes"]])
    blocks: list[dict[str, Any]] = [
        {"type": "kv", "rows": kv},
        {
            "type": "table",
            "columns": [
                {"key": "metric", "label": "Metric", "format": "text"},
                {"key": "val", "label": "Validation", "format": "ci", "align": "right"},
                {"key": "test", "label": "Test", "format": "ci", "align": "right"},
            ],
            "rows": rows,
            "caption": "Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.",
        },
    ]
    slices = test.get("slices", {})
    by_history = [
        {"slice": label, "ndcg": slices[key]["ndcg@10"], "users": slices[key]["n_users"]["value"]}
        for key, label in (
            ("history_1_4", "1 to 4 items"),
            ("history_5_19", "5 to 19 items"),
            ("history_20_plus", "20 or more"),
        )
        if key in slices and "ndcg@10" in slices[key]
    ]
    if by_history:
        blocks.append(
            {
                "type": "table",
                "title": "By history length (test)",
                "columns": [
                    {"key": "slice", "label": "History", "format": "text"},
                    {"key": "ndcg", "label": "NDCG@10", "format": "ci", "align": "right"},
                    {"key": "users", "label": "Users", "format": "integer", "align": "right"},
                ],
                "rows": by_history,
            }
        )
    blocks.extend(_reference_check(name))
    blocks.extend(
        {"type": "note", "tone": "info", "text": line}
        for line in (against_peers(name, test), on_new_items(name))
        if line
    )
    if use:
        blocks.append({"type": "note", "tone": "info", "text": f"Use it for: {use}"})
    if caveat:
        blocks.append({"type": "note", "tone": "warning", "text": f"Watch out for: {caveat}"})
    return {"id": name, "title": name, "text": "", "blocks": blocks}


def build(dataset_version: str = "") -> dict[str, Any]:
    names = sorted(p.stem for p in (runner.EVAL_DIR / "test").glob("*.json"))
    sections = [c for c in (card(n) for n in names) if c is not None]

    def ndcg(section: dict[str, Any]) -> float:
        rows = section["blocks"][1]["rows"]
        return next((r["test"]["value"] for r in rows if r["metric"] == "NDCG@10"), 0.0)

    sections.sort(key=lambda s: -ndcg(s))
    overview = {
        "id": "overview",
        "title": "All models",
        "text": (
            "Every model is evaluated the same way: tuned on the validation period, refitted on train plus "
            "validation, and scored once on the test period through the same score() the store serves. "
            "The cards below are generated from the saved runs."
        ),
        "blocks": [
            {
                "type": "table",
                "columns": [
                    {"key": "model", "label": "Model", "format": "text"},
                    {"key": "family", "label": "Family", "format": "text"},
                    {"key": "ndcg", "label": "Test NDCG@10", "format": "ci", "align": "right"},
                    {"key": "coverage", "label": "Coverage@10", "format": "percent", "align": "right"},
                ],
                "rows": [
                    {
                        "model": s["id"],
                        "family": s["blocks"][0]["rows"][0][1],
                        "ndcg": next(r["test"] for r in s["blocks"][1]["rows"] if r["metric"] == "NDCG@10"),
                        "coverage": next(
                            (
                                r["test"]["value"]
                                for r in s["blocks"][1]["rows"]
                                if r["metric"] == "Coverage@10"
                            ),
                            None,
                        ),
                    }
                    for s in sections
                ],
            }
        ],
    }
    return {
        "kind": "model_cards",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data": {
            "title": "Model cards",
            "summary": f"{len(sections)} models, each with its data, settings, scores and known limits.",
            "badges": [{"label": f"dataset {dataset_version}", "tone": "neutral"}] if dataset_version else [],
            "sections": [overview, *sections],
        },
    }


def write(dataset_version: str = "") -> Path:
    runner.LAB_DIR.mkdir(parents=True, exist_ok=True)
    path = runner.LAB_DIR / "model_cards.json"
    path.write_text(json.dumps(build(dataset_version), indent=2, default=float))
    return path
