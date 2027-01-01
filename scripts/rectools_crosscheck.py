# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["rectools==0.19.0"]
# ///
"""Score this project's ranked lists with RecTools and compare with this project's own numbers.

Run it with uv, which builds a throwaway environment from the header above (the project's own
environment does not hold RecTools and is not touched):

    uv run --no-sync python -m reco eval export-crosscheck     # lists, relevant items, our values
    uv run scripts/rectools_crosscheck.py                      # RecTools on the same lists

It reads `artifacts/eval/checks/rectools/{reco,interactions}.csv` and `ours.json`, and writes
`result.json` next to them. A metric whose definition is the same in both must agree to 1e-9; the
script exits with 1 when one does not. NDCG is computed both ways RecTools offers, when it offers
two, because that is where the libraries differ.
"""

from __future__ import annotations

import inspect
import json
import sys
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from rectools import Columns
from rectools.metrics import MRR, NDCG, HitRate, Precision, Recall, calc_metrics

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "artifacts" / "eval" / "checks" / "rectools"
TOLERANCE = 1e-9


def main(directory: Path = DIR) -> int:
    ours_doc = json.loads((directory / "ours.json").read_text(encoding="utf-8"))
    ours: dict[str, float] = ours_doc["ours"]
    ks: list[int] = ours_doc["ks"]
    names = {"user_id": Columns.User, "item_id": Columns.Item, "rank": Columns.Rank}
    reco = pd.read_csv(directory / "reco.csv").rename(columns=names)
    interactions = pd.read_csv(directory / "interactions.csv").rename(columns=names)

    ndcg_options = inspect.signature(NDCG).parameters
    two_ndcgs = "divide_by_achievable" in ndcg_options
    metrics = {}
    for k in ks:
        metrics[f"recall@{k}"] = Recall(k=k)
        metrics[f"precision@{k}"] = Precision(k=k)
        metrics[f"mrr@{k}"] = MRR(k=k)
        metrics[f"hitrate@{k}"] = HitRate(k=k)
        if two_ndcgs:
            metrics[f"ndcg@{k}"] = NDCG(k=k, log_base=2, divide_by_achievable=True)
            metrics[f"ndcg_over_k@{k}"] = NDCG(k=k, log_base=2, divide_by_achievable=False)
        else:
            metrics[f"ndcg_over_k@{k}"] = NDCG(k=k, log_base=2)
    theirs = {
        name: float(value)
        for name, value in calc_metrics(metrics, reco=reco, interactions=interactions).items()
    }

    rows = []
    worst = 0.0
    for name in sorted(ours, key=lambda n: (n.split("@")[0], int(n.split("@")[1]))):
        if name not in theirs:
            rows.append(
                {
                    "metric": name,
                    "ours": ours[name],
                    "rectools": None,
                    "difference": None,
                    "same_definition": False,
                }
            )
            continue
        difference = theirs[name] - ours[name]
        worst = max(worst, abs(difference))
        rows.append(
            {
                "metric": name,
                "ours": ours[name],
                "rectools": theirs[name],
                "difference": difference,
                "same_definition": True,
            }
        )
    other = [
        {"metric": name, "rectools": value, "ours_same_k": ours.get(name.replace("ndcg_over_k", "ndcg"))}
        for name, value in sorted(theirs.items())
        if name.startswith("ndcg_over_k")
    ]
    agree = worst <= TOLERANCE and all(row["same_definition"] for row in rows)
    result = {
        "rectools_version": version("rectools"),
        "python": sys.version.split()[0],
        "model": ours_doc["model"],
        "dataset_version": ours_doc["dataset_version"],
        "split": ours_doc["split"],
        "n_users": ours_doc["n_users"],
        "tolerance": TOLERANCE,
        "largest_difference": worst,
        "agree": agree,
        "ndcg_with_achievable_ideal_offered": two_ndcgs,
        "compared": rows,
        "ndcg_with_the_ideal_taken_over_k": other,
    }
    (directory / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(
        f"RecTools {result['rectools_version']}, {ours_doc['model']}, {ours_doc['n_users']:,} users, {ours_doc['split']} period"
    )
    for row in rows:
        if row["rectools"] is None:
            print(
                f"  {row['metric']:<14} ours {row['ours']:.9f}   RecTools has no metric with this definition"
            )
        else:
            print(
                f"  {row['metric']:<14} ours {row['ours']:.9f}   RecTools {row['rectools']:.9f}   difference {row['difference']:+.2e}"
            )
    for row in other:
        print(
            f"  {row['metric']:<18} RecTools {row['rectools']:.9f}   (ideal taken over k; ours, over min(relevant, k): {row['ours_same_k']:.9f})"
        )
    print("agree" if agree else "DO NOT AGREE")
    return 0 if agree else 1


if __name__ == "__main__":
    # An optional argument names another folder holding the three exported files.
    raise SystemExit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else DIR))
