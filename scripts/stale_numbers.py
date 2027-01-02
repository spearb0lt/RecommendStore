"""Find the numbers in the hand-written documents that a rebuild has replaced.

The generated pages follow the result files by themselves. The hand-written ones (the README, the
report, the portfolio entry, the pages on single models) quote numbers that somebody typed, and
after the models are tuned again those stay behind silently. This script compares the result
files of a backup with the ones in the checkout now, and lists every line of a hand-written
document that still shows a value of the backup that the checkout no longer has.

    uv run --no-sync python scripts/stale_numbers.py                       # backup: before-tuning
    uv run --no-sync python scripts/stale_numbers.py --backup artifacts/backup/before-refresh

The backup has the layout `scripts/adopt_tuned.py --apply` and `scripts/rebuild_after_tuning.sh`
write: each replaced file under its path in the checkout, directly or under `derived/`.

It is a work list, not a proof. Values are compared as the documents print them, with four and
with three decimals; a value whose printed form did not change is not listed. A line is

- "named" when it also names the model (or the row of a study) the value belonged to;
- "named?" when it does, but the same file still holds these digits for another value now
  (an interval bound that stayed while a slice moved): probably current, read it;
- "near" when the name stands within two lines of it and not on the line itself (prose that
  wraps; four-decimal values outside tables only);
- "unnamed" when it names nothing: listed for four-decimal values that are no longer a value of
  any result file.

Settings (`params`) are not compared, and the per-slice rows only with `--slices`. A number a
document derives itself (a ratio, a difference, a percentage) is not found by this: read the
sentences around every listed line. Exit code 1 when a named line is found.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

GENERATED = "Do not edit by hand"
# result files only: saved models and indexes hold weights and tables, not quoted results
RESULT_ROOTS = ("artifacts/eval", "artifacts/ops", "artifacts/rl")
SKIP_KEYS = {"seconds", "fit_seconds", "evaluated_at", "generated_at", "tuned_at", "seed", "params"}
FORMATS = ("{:.4f}", "{:.3f}")
ROW_KEYS = ("label", "model", "policy", "name", "variant", "id")
KINDS = ("named", "named?", "near", "unnamed")
# a value as the documents print it; not a part of a longer number or of a version
NUMBER = re.compile(r"(?<![\d.])\d\.\d{3,4}(?!\d|\.\d)")


@dataclass(frozen=True)
class Change:
    source: str  # path of the result file in the checkout
    where: str  # path of the value inside the file
    old: str
    new: str

    @property
    def names(self) -> tuple[str, ...]:
        """Words that tie a document line to this value: the file's name (a model, for a model's
        row) and the labels of the rows the value sits in."""
        return tuple(
            dict.fromkeys([Path(self.source).stem, *re.findall(r"\[([^\]]*[^\]\d][^\]]*)\]", self.where)])
        )


def leaves(node: object, path: str = "", skip: frozenset[str] = frozenset()) -> Iterator[tuple[str, float]]:
    """Every number of a JSON document with the path that leads to it."""
    if isinstance(node, bool):
        return
    if isinstance(node, (int, float)):
        yield path, float(node)
    elif isinstance(node, dict):
        for key, value in node.items():
            if key not in SKIP_KEYS and key not in skip:
                yield from leaves(value, f"{path}.{key}" if path else str(key), skip)
    elif isinstance(node, list):
        labels = _row_labels(node)
        for i, value in enumerate(node):
            yield from leaves(value, f"{path}[{labels[i] if labels else i}]", skip)


def _row_labels(rows: list[object]) -> list[str] | None:
    """The names of a list's rows, when every row has one and no two share it: a row is then
    compared with the row of the same name, wherever it stands in the other file."""
    for key in ROW_KEYS:
        values = [row.get(key) if isinstance(row, dict) else None for row in rows]
        if rows and all(isinstance(v, str) and v for v in values) and len(set(values)) == len(values):
            return [str(v) for v in values]
    return None


def printed(value: float) -> set[str]:
    """The forms a document shows the value in. Whole numbers and values from 1 up are left out:
    counts and sizes repeat all over the documents and would match anything."""
    if not 0 < abs(value) < 1:
        return set()
    return {fmt.format(value) for fmt in FORMATS if float(fmt.format(value)) != 0}


def _numbers(path: Path, skip: frozenset[str]) -> dict[str, float] | None:
    try:
        return dict(leaves(json.loads(path.read_text(encoding="utf-8")), skip=skip))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None


def changes(backup: Path, checkout: Path, skip: frozenset[str] = frozenset()) -> list[Change]:
    """The values of the backup's result files whose printed form differs in the checkout."""
    out: list[Change] = []
    for base in (backup, backup / "derived"):
        for root in RESULT_ROOTS:
            for old_file in sorted((base / root).rglob("*.json")) if (base / root).is_dir() else []:
                rel = old_file.relative_to(base).as_posix()
                new_file = checkout / rel
                if not new_file.is_file():
                    continue
                old, new = _numbers(old_file, skip), _numbers(new_file, skip)
                if old is None or new is None:
                    continue
                for where, value in old.items():
                    if where not in new:
                        continue
                    was = printed(value)
                    for fmt in FORMATS:
                        a, b = fmt.format(value), fmt.format(new[where])
                        if a in was and a != b:
                            out.append(Change(rel, where, a, b))
    return out


def current_values(checkout: Path, skip: frozenset[str] = frozenset()) -> dict[str, set[str]]:
    """The printed values each result file of the checkout holds now."""
    have: dict[str, set[str]] = {}
    for root in RESULT_ROOTS:
        for path in (checkout / root).rglob("*.json") if (checkout / root).is_dir() else []:
            numbers = _numbers(path, skip)
            if numbers is not None:
                have[path.relative_to(checkout).as_posix()] = set().union(*map(printed, numbers.values()))
    return have


def hand_written(checkout: Path) -> list[Path]:
    docs = [checkout / "README.md", *sorted((checkout / "docs").glob("*.md"))]
    return [
        d
        for d in docs
        if d.is_file() and GENERATED not in d.read_text(encoding="utf-8", errors="replace")[:400]
    ]


def _mentions(line: str, name: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", line, re.IGNORECASE) is not None


def find(
    docs: list[Path], found: list[Change], current: dict[str, set[str]], anywhere: set[str]
) -> list[dict[str, object]]:
    """Document lines that show an old value. `current` holds, for each result file, the compared
    values it has now; `anywhere` every value of every result file, slices included."""
    by_old: dict[str, list[Change]] = {}
    for change in found:
        by_old.setdefault(change.old, []).append(change)
    hits: list[dict[str, object]] = []
    for doc in docs:
        text = doc.read_text(encoding="utf-8", errors="replace").splitlines()
        for no, line in enumerate(text, start=1):
            around = " ".join(text[max(0, no - 3) : no + 2])
            prose = not line.lstrip().startswith("|")  # a table's neighbouring rows are other models
            for token in dict.fromkeys(m.group(0) for m in NUMBER.finditer(line)):
                candidates = by_old.get(token, [])
                named = [c for c in candidates if any(_mentions(line, n) for n in c.names)]
                sure = [c for c in named if token not in current.get(c.source, set())]
                near = [
                    c
                    for c in candidates
                    if prose
                    and len(token) == 6
                    and token not in current.get(c.source, set())
                    and any(_mentions(around, n) for n in c.names)
                ]
                if sure:
                    kind, which = "named", sure
                elif named:
                    kind, which = "named?", named
                elif near:
                    kind, which = "near", near
                elif candidates and len(token) == 6 and token not in anywhere:
                    kind, which = "unnamed", candidates
                else:
                    continue
                hits.append({"doc": doc, "line": no, "old": token, "kind": kind, "changes": which})
    return hits


def report(hits: list[dict[str, object]], checkout: Path) -> str:
    lines: list[str] = []
    for hit in hits:
        doc = Path(str(hit["doc"])).relative_to(checkout).as_posix()
        seen = list(dict.fromkeys((c.source, c.where, c.new) for c in hit["changes"]))  # type: ignore[union-attr]
        first = "; ".join(f"{src} {where} is now {new}" for src, where, new in seen[:3])
        more = f" (+{len(seen) - 3} more)" if len(seen) > 3 else ""
        lines.append(f"{doc}:{hit['line']}: {hit['old']} [{hit['kind']}] {first}{more}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkout", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--backup", type=Path, default=None, help="default: artifacts/backup/before-tuning")
    parser.add_argument("--slices", action="store_true", help="compare the per-slice rows too")
    args = parser.parse_args()
    checkout: Path = args.checkout.resolve()
    backup: Path = (args.backup or checkout / "artifacts" / "backup" / "before-tuning").resolve()
    if not backup.is_dir():
        print(f"no backup at {backup}", file=sys.stderr)
        return 2
    skip = frozenset() if args.slices else frozenset({"slices"})
    found = changes(backup, checkout, skip)
    docs = hand_written(checkout)
    anywhere: set[str] = set().union(*current_values(checkout).values(), set())
    hits = find(docs, found, current_values(checkout, skip), anywhere)
    count = {kind: sum(1 for h in hits if h["kind"] == kind) for kind in KINDS}
    print(report(hits, checkout))
    print(
        f"{len(found)} printed values changed in the result files; {len(docs)} hand-written documents read; "
        "old values still shown: " + ", ".join(f"{count[kind]} {kind}" for kind in KINDS)
    )
    return 1 if count["named"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
