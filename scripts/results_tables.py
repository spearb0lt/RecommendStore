"""Refresh the model tables of README.md and docs/report.md from the saved test rows.

The two tables are part of hand-written documents, so nothing regenerates them when a model is
retrained. This script rewrites the number cells of every row from
`artifacts/eval/test/<model>.json` and the trial count from `configs/models/<model>.yaml`, keeps
the text cells (family, kind) as they are, and sorts the rows by NDCG@10 again.

    uv run --no-sync python scripts/results_tables.py            # show what would change, exit 1 if anything
    uv run --no-sync python scripts/results_tables.py --write    # rewrite the tables

Only rows that are already in a table are touched: adding or removing a model stays a decision
made by hand. A row whose model has no saved test row stops the run. The prose around the tables
is not touched; `scripts/stale_numbers.py` lists the prose lines that still quote old values.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _value(row: dict[str, Any], metric: str) -> float:
    return float(row["metrics"][metric]["value"])


def _interval(row: dict[str, Any], _cfg: dict[str, Any]) -> str:
    m = row["metrics"]["ndcg@10"]
    return f"{m['ci_low']:.4f} to {m['ci_high']:.4f}"


def _share(row: dict[str, Any], _cfg: dict[str, Any]) -> str:
    """Coverage as a share: three decimals, four under 0.001 so that a tiny value is not 0.000."""
    v = _value(row, "coverage@10")
    return f"{v:.4f}" if 0 < v < 0.001 else f"{v:.3f}"


def _trials(_row: dict[str, Any], cfg: dict[str, Any]) -> str:
    if "trials" not in cfg:
        raise SystemExit("a table has a Trials column and a model's config states no `trials`")
    return str(cfg["trials"])


Cell = Callable[[dict[str, Any], dict[str, Any]], str]

# Table header -> how each number column is written. Columns that are not named keep their text.
TABLES: dict[str, dict[str, dict[str, Cell]]] = {
    "README.md": {
        "| Model | Family | NDCG@10 | Interval | Recall@10 | Coverage@10 |": {
            "NDCG@10": lambda r, c: f"{_value(r, 'ndcg@10'):.4f}",
            "Interval": _interval,
            "Recall@10": lambda r, c: f"{_value(r, 'recall@10'):.4f}",
            "Coverage@10": lambda r, c: f"{_value(r, 'coverage@10') * 100:.1f}%",
        }
    },
    "docs/report.md": {
        "| Model | Kind | NDCG@10 | 95% interval | Recall@10 | Coverage@10 | Trials |": {
            "NDCG@10": lambda r, c: f"{_value(r, 'ndcg@10'):.4f}",
            "95% interval": _interval,
            "Recall@10": lambda r, c: f"{_value(r, 'recall@10'):.4f}",
            "Coverage@10": _share,
            "Trials": _trials,
        }
    },
}

_MODEL = re.compile(r"^`([a-z0-9_]+)`$")


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def refresh(text: str, header: str, columns: dict[str, Cell], root: Path) -> str:
    """The document with one table's rows rewritten. The table is found by its header line."""
    lines = text.split("\n")
    try:
        start = lines.index(header)
    except ValueError:
        raise SystemExit(f"table header not found: {header}") from None
    names = _cells(header)
    first = start + 2  # the header and the alignment line
    last = first
    while last < len(lines) and lines[last].startswith("|"):
        last += 1
    rows: list[tuple[float, int, str]] = []
    for position, line in enumerate(lines[first:last]):
        cells = _cells(line)
        found = _MODEL.match(cells[0])
        if found is None or len(cells) != len(names):
            raise SystemExit(f"not a model row: {line}")
        name = found.group(1)
        path = root / "artifacts" / "eval" / "test" / f"{name}.json"
        if not path.is_file():
            raise SystemExit(f"{name} is in a table and has no saved test row ({path})")
        row = json.loads(path.read_text(encoding="utf-8"))
        cfg_path = root / "configs" / "models" / f"{name}.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        for i, column in enumerate(names):
            if column in columns:
                cells[i] = columns[column](row, cfg or {})
        # Unrounded NDCG@10 orders the rows; the old position settles an exact tie.
        rows.append((-_value(row, "ndcg@10"), position, "| " + " | ".join(cells) + " |"))
    lines[first:last] = [line for _, _, line in sorted(rows)]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write", action="store_true", help="rewrite the documents")
    parser.add_argument("--root", default=str(ROOT), help="the checkout to read and write")
    args = parser.parse_args()
    root = Path(args.root)
    changed = 0
    for doc, tables in TABLES.items():
        path = root / doc
        before = path.read_text(encoding="utf-8")
        after = before
        for header, columns in tables.items():
            after = refresh(after, header, columns, root)
        if after == before:
            print(f"{doc}: up to date")
            continue
        changed += 1
        diff = difflib.unified_diff(before.split("\n"), after.split("\n"), doc, doc, lineterm="", n=0)
        print("\n".join(diff))
        if args.write:
            path.write_text(after, encoding="utf-8", newline="\n")
            print(f"{doc}: rewritten")
    if changed and not args.write:
        print(f"{changed} document(s) differ from the saved rows; pass --write to rewrite the tables")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
