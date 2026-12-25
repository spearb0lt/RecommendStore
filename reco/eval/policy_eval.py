"""Offline evaluation of whole policies, through the serving engine.

A model's row on the leaderboard says how good one scorer is. What the store serves is a policy:
several retrievers merged, a ranker, re-rankers, and a sampling step. `ServedPolicy` wraps
`Engine.recommend` as a `Recommender`, so the evaluator that scores models scores policies too, with
the same users, the same exclusions and the same metrics. Nothing is re-implemented for the offline
side: the list that is measured is the list the engine built.

Two readings of one request:

    greedy    the candidate pool in its final order, before the exploration layer samples from it
    sampled   the slate the shopper would actually see (sampled positions first, then the rest of the
              pool in order), which is what exploration costs in accuracy

The ablation table is the same request under a sequence of policies, each adding one stage.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from reco.data.store import TEST, Dataset
from reco.eval import runner
from reco.eval.evaluator import EvalConfig, EvalResult, evaluate
from reco.models.base import HistoryBatch, Recommender

_OUTSIDE = -1.0e6


class ServedPolicy(Recommender):
    """One policy on one surface, as a scorer over the full catalog."""

    family = "pipeline"

    def __init__(
        self, engine: Any, policy_id: str, surface: str = "home_for_you", sampled: bool = False, seed: int = 0
    ) -> None:
        super().__init__(policy_id=policy_id, surface=surface, sampled=sampled, seed=seed)
        self.engine = engine
        self.name = policy_id + (" (sampled)" if sampled else "")
        self.n_items = engine.catalog.n_items
        spec = engine.book.get(policy_id)
        if spec is None:
            raise KeyError(f"unknown policy {policy_id}")
        self.family = spec.family

    def fit(self, ds: Dataset, upto: int = 0) -> ServedPolicy:
        raise RuntimeError("a policy is assembled from fitted models; there is nothing to fit")

    def order(self, history: np.ndarray, now_ms: int | None, request: int) -> list[int]:
        from reco.serving.engine import RecContext

        slate = self.engine.recommend(
            RecContext(
                surface=self.params["surface"],
                policy_id=self.params["policy_id"],
                history=[int(i) for i in history],
                now_ms=now_ms,
                seed=int(self.params["seed"]) * 1_000_003 + request,
            )
        )
        if slate.policy.id != self.params["policy_id"]:
            raise RuntimeError(
                f"{self.params['policy_id']} is not available (served by {slate.policy.id}); "
                "an ablation row must be the policy it says it is"
            )
        if not self.params["sampled"]:
            return slate.pool_ids
        shown = set(slate.items)
        return slate.items + [i for i in slate.pool_ids if i not in shown]

    def score(self, batch: HistoryBatch) -> np.ndarray:
        out = np.full((len(batch), self.n_items), _OUTSIDE, dtype=np.float32)
        for row, history in enumerate(batch.items):
            # the request number is derived from the history, so a user gets the same draw in every run
            request = int(np.asarray(history, dtype=np.int64).sum() % 2_000_000_011) + len(history)
            ids = self.order(history, batch.now_ms, request)
            if ids:
                out[row, np.asarray(ids, dtype=np.int64)] = -np.arange(len(ids), dtype=np.float32)
        return out

    def _save(self, path: Path) -> None:  # pragma: no cover - a policy is configuration, not an artifact
        raise RuntimeError("policies are not saved as models")

    def _load(self, path: Path) -> None:  # pragma: no cover
        raise RuntimeError("policies are not saved as models")


def load_engine() -> Any:
    """The engine the API builds, over the saved artifacts."""
    from reco.serving.catalog import Catalog
    from reco.serving.engine import Engine, ModelStore
    from reco.serving.policy import load_policies

    return Engine(Catalog.load(), load_policies(), ModelStore())


def evaluate_policy(
    engine: Any,
    ds: Dataset,
    policy_id: str,
    sampled: bool = False,
    split: int = TEST,
    max_users: int | None = 10_000,
    seed: int = 0,
    n_boot: int = 300,
) -> EvalResult:
    """Score one policy on the fixed-seed user sample. Top 10 only: a slate is twelve items."""
    model = ServedPolicy(engine, policy_id, sampled=sampled, seed=seed)
    return evaluate(
        model, ds, EvalConfig(split=split, ks=(10,), max_users=max_users, n_boot=n_boot, seed=seed)
    )


# One row per stage of the default pipeline, then the re-ranker variants and the cost of exploration.
# (label, policy id, sampled, what the row adds)
ABLATION: tuple[tuple[str, str, bool, str], ...] = (
    ("Best classical retriever", "rp3beta", False, "One item-to-item model."),
    ("Best neural retriever", "twotower", False, "One neural retriever."),
    ("Merged retrievers", "for_you_plain", False, "Weighted reciprocal rank fusion of the retrievers."),
    ("+ learned ranker", "for_you_ranked", False, "LightGBM re-scores the merged candidates."),
    ("+ diversity (served default)", "for_you", False, "Category and brand diversity on top of the ranker."),
    ("  as shown, with exploration", "for_you", True, "The sampled slate the shopper sees."),
    ("Ranker + MMR", "for_you_mmr", False, "Maximal marginal relevance instead of the default re-rank."),
    ("Ranker + DPP", "for_you_dpp", False, "Determinantal point process re-rank."),
    ("Ranker + calibration", "for_you_calibrated", False, "Category mix calibrated to the history."),
    ("Ranker + exposure cap", "for_you_exposure", False, "A cap on the head's share of exposure."),
    ("Ranker + brand rule", "for_you_rules", False, "At most one item per brand."),
    (
        "Compact pipeline (live profile)",
        "for_you_compact",
        False,
        "Seven classical retrievers, a ranker trained on those seven, diversity. No neural model.",
    ),
    ("Classical hybrid, no ranker", "for_you_lite", False, "Five classical retrievers merged, diversity."),
)

_COLUMNS = (
    ("ndcg@10", "NDCG@10", "ci"),
    ("recall@10", "Recall@10", "ci"),
    ("coverage@10", "Coverage@10", "percent"),
    ("diversity@10", "Diversity@10", "number"),
    ("novelty@10", "Novelty@10", "number"),
    ("avg_popularity@10", "Avg. popularity", "integer"),
)


def run_ablation(
    ds: Dataset, engine: Any | None = None, max_users: int | None = 10_000, seed: int = 0
) -> dict[str, Any]:
    engine = engine or load_engine()
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    for label, policy_id, sampled, adds in ABLATION:
        if (
            engine.book.get(policy_id) is None
            or not engine.available(policy_id)
            or engine.missing_models(policy_id)
        ):
            skipped.append(policy_id)
            continue
        t0 = time.time()
        result = evaluate_policy(engine, ds, policy_id, sampled=sampled, max_users=max_users, seed=seed)
        row = {
            "label": label,
            "policy": policy_id,
            "sampled": sampled,
            "adds": adds,
            "n_users": result.n_users,
            "seconds": round(time.time() - t0, 1),
            "metrics": runner._finite(result.metrics),
        }
        rows.append(row)
        runner._log(
            f"ablation {label.strip()} [{policy_id}{' sampled' if sampled else ''}]: "
            f"ndcg@10={result.metrics['ndcg@10']['value']:.4f} cov@10={result.metrics['coverage@10']['value']:.3f} "
            f"({row['seconds']}s)"
        )
    out = {
        "dataset_version": ds.version,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_users": rows[0]["n_users"] if rows else 0,
        "rows": rows,
        "skipped": sorted(set(skipped)),
    }
    path = runner.EVAL_DIR / "ablation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=float))
    return out


def lab_doc(result: dict[str, Any]) -> dict[str, Any]:
    rows = result["rows"]

    def value(row: dict[str, Any], key: str) -> float | None:
        return row["metrics"].get(key, {}).get("value")

    table_rows = []
    for row in rows:
        cells: dict[str, Any] = {"stage": row["label"].strip(), "policy": row["policy"], "adds": row["adds"]}
        for key, _, fmt in _COLUMNS:
            cells[key] = row["metrics"].get(key) if fmt == "ci" else value(row, key)
        table_rows.append(cells)
    stages = [r for r in rows if not r["label"].startswith("Ranker +")]
    by_policy = {(r["policy"], r["sampled"]): r for r in rows}
    merged, ranked = by_policy.get(("for_you_plain", False)), by_policy.get(("for_you_ranked", False))
    served, shown = by_policy.get(("for_you", False)), by_policy.get(("for_you", True))
    parts = []
    if merged and ranked and value(merged, "ndcg@10"):
        gain = value(ranked, "ndcg@10") / value(merged, "ndcg@10") - 1
        parts.append(f"The learned ranker changes NDCG@10 by {gain:+.0%} over the merged retrievers.")
    if served and shown and value(served, "ndcg@10"):
        cost = value(shown, "ndcg@10") / value(served, "ndcg@10") - 1
        parts.append(f"Exploration costs {-cost:.0%} of NDCG@10 on the served policy.")
    blocks: list[dict[str, Any]] = [
        {
            "type": "table",
            "columns": [
                {"key": "stage", "label": "Stage", "format": "text"},
                {"key": "policy", "label": "Policy", "format": "text"},
                *[{"key": key, "label": lab, "format": fmt, "align": "right"} for key, lab, fmt in _COLUMNS],
            ],
            "rows": table_rows,
            "caption": (
                f"Test period, {result['n_users']:,} users, top 10 of the list the engine built. Brackets are 95% "
                "bootstrap intervals over users."
            ),
        },
        {
            "type": "bar",
            "title": "NDCG@10 as stages are added",
            "y_label": "NDCG@10",
            "categories": [r["label"].strip() for r in stages],
            "series": [
                {
                    "name": "NDCG@10",
                    "values": [value(r, "ndcg@10") or 0.0 for r in stages],
                    "errors": [
                        [
                            r["metrics"]["ndcg@10"].get("ci_low") or value(r, "ndcg@10") or 0.0,
                            r["metrics"]["ndcg@10"].get("ci_high") or value(r, "ndcg@10") or 0.0,
                        ]
                        for r in stages
                    ],
                }
            ],
            "horizontal": True,
        },
        {
            "type": "scatter",
            "title": "Accuracy against catalog coverage",
            "x_label": "Coverage@10",
            "y_label": "NDCG@10",
            "points": [
                {
                    "x": value(r, "coverage@10"),
                    "y": value(r, "ndcg@10"),
                    "label": r["label"].strip(),
                    "group": "sampled" if r["sampled"] else "greedy",
                }
                for r in rows
                if value(r, "coverage@10") is not None
            ],
        },
    ]
    if result.get("skipped"):
        blocks.append(
            {
                "type": "note",
                "tone": "warning",
                "text": "Not measured, because a model the policy needs is not loaded: "
                + ", ".join(result["skipped"]),
            }
        )
    return {
        "kind": "ablation",
        "generated_at": result["generated_at"],
        "data": {
            "title": "Ablation",
            "summary": " ".join(parts)
            or "What each stage of the pipeline adds, measured on the test period.",
            "badges": [{"label": f"dataset {result['dataset_version']}", "tone": "neutral"}],
            "sections": [
                {
                    "id": "stages",
                    "title": "What each stage adds",
                    "text": (
                        "Every row is a policy from configs/policies.yaml, run through the serving engine for the "
                        "same users. Rows are scored on the candidate pool in its final order; the row marked "
                        "'as shown' is scored on the sampled slate, so the gap to the row above it is the price "
                        "of logging data that off-policy evaluation can use."
                    ),
                    "blocks": blocks,
                }
            ],
        },
    }


def write(result: dict[str, Any]) -> Path:
    runner.LAB_DIR.mkdir(parents=True, exist_ok=True)
    path = runner.LAB_DIR / "ablation.json"
    path.write_text(json.dumps(lab_doc(result), indent=2, default=float))
    return path
