"""Compare the saved test rows of two runs, model by model.

For a reproduction (the pipeline run again on another machine) and for a before/after check:

    uv run --no-sync python scripts/compare_rows.py artifacts/eval/test artifacts/colab/<stamp>/artifacts/eval/test
    uv run --no-sync python scripts/compare_rows.py A B --models popular,rp3beta --metrics ndcg@10,recall@10

A is the reference: for each metric the table shows both values, the decimal places to which
they agree, and whether B's value lies inside A's 95% interval. Rows scored on different numbers
of users are marked, because then the two are not the same users. Models that only one side has
are listed below the table. Exit code 1 when a value of B lies outside A's interval.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_METRICS = ("ndcg@10", "recall@10", "coverage@10")


def agree_digits(a: float, b: float, limit: int = 6) -> int:
    """The number of decimal places to which the two values print the same (0 to `limit`)."""
    digits = 0
    for places in range(1, limit + 1):
        if f"{a:.{places}f}" != f"{b:.{places}f}":
            break
        digits = places
    return digits


def load(folder: Path) -> dict[str, dict]:
    rows = {}
    for path in sorted(folder.glob("*.json")):
        try:
            rows[path.stem] = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
    return rows


def compare(a: dict[str, dict], b: dict[str, dict], metrics: tuple[str, ...]) -> list[dict]:
    """One entry per model both sides have and per metric both rows hold."""
    out = []
    for model in sorted(set(a) & set(b)):
        ra, rb = a[model], b[model]
        for metric in metrics:
            ma, mb = ra.get("metrics", {}).get(metric), rb.get("metrics", {}).get(metric)
            if not ma or not mb:
                continue
            low, high = ma.get("ci_low"), ma.get("ci_high")
            inside = None if low is None or high is None else bool(low <= mb["value"] <= high)
            out.append(
                {
                    "model": model,
                    "metric": metric,
                    "a": ma["value"],
                    "a_low": low,
                    "a_high": high,
                    "b": mb["value"],
                    "digits": agree_digits(ma["value"], mb["value"]),
                    "inside": inside,
                    "same_users": ra.get("n_users") == rb.get("n_users"),
                }
            )
    return out


def table(entries: list[dict]) -> str:
    lines = ["| Model | Metric | A | B | Agree to | B inside A's interval |", "|---|---|---|---|---|---|"]
    for e in entries:
        interval = "" if e["a_low"] is None else f" [{e['a_low']:.4f}, {e['a_high']:.4f}]"
        inside = {True: "yes", False: "**no**", None: "no interval"}[e["inside"]]
        if not e["same_users"]:
            inside += " (other users)"
        lines.append(
            f"| `{e['model']}` | {e['metric']} | {e['a']:.6f}{interval} | {e['b']:.6f} | "
            f"{e['digits']} place{'' if e['digits'] == 1 else 's'} | {inside} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("a", type=Path, help="folder of the reference rows (<model>.json)")
    parser.add_argument("b", type=Path, help="folder of the rows to compare")
    parser.add_argument("--models", default="", help="comma-separated; default: every model both have")
    parser.add_argument("--metrics", default=",".join(DEFAULT_METRICS))
    args = parser.parse_args()
    for folder in (args.a, args.b):
        if not folder.is_dir():
            print(f"no folder {folder}", file=sys.stderr)
            return 2
    a, b = load(args.a), load(args.b)
    wanted = {m.strip() for m in args.models.split(",") if m.strip()}
    if wanted:
        a = {k: v for k, v in a.items() if k in wanted}
        b = {k: v for k, v in b.items() if k in wanted}
    metrics = tuple(m.strip() for m in args.metrics.split(",") if m.strip())
    entries = compare(a, b, metrics)
    print(table(entries))
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a:
        print(f"\nonly in A: {', '.join(only_a)}")
    if only_b:
        print(f"only in B: {', '.join(only_b)}")
    outside = sorted({e["model"] for e in entries if e["inside"] is False})
    print(
        f"\n{len({e['model'] for e in entries})} models compared; "
        + (
            f"outside A's interval: {', '.join(outside)}"
            if outside
            else "every value of B is inside A's interval"
        )
    )
    return 1 if outside else 0


if __name__ == "__main__":
    raise SystemExit(main())
