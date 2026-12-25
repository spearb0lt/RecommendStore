"""Lab documents as Markdown, so that what the Lab shows can also be read in the repository.

One renderer for every document kind (the format is in docs/lab-documents.md): the model cards,
the leaderboard-style analyses and the result tables of the README all come out of the same JSON
the Lab renders, so a number cannot differ between the two. Numbers are formatted the way the
web app formats them (apps/web/src/lib/format.ts). Charts become data tables, and long series are
thinned to a readable number of rows; rows of product tiles are left out, because a list of item
ids says nothing on paper.
"""

from __future__ import annotations

import math
from typing import Any

MAX_CHART_ROWS = 24  # a chart with more x positions than this is thinned evenly, ends kept
NUMERIC = {"number", "percent", "currency", "integer", "ci"}
TONE_LABEL = {
    "neutral": "Note",
    "info": "Note",
    "warning": "Caution",
    "success": "Result",
    "danger": "Warning",
}


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _digits(x: float) -> int:
    return 4 if x != 0 and abs(x) < 0.1 else 3


def metric(x: float, digits: int | None = None) -> str:
    """A unitless metric: three decimals (four below 0.1), grouped digits from 1,000 up."""
    if not math.isfinite(x):
        return "n/a"
    if abs(x) >= 1000 or (float(x).is_integer() and abs(x) >= 10):
        return f"{round(x):,}"
    return f"{x:.{_digits(x) if digits is None else digits}f}"


def _ci(value: Any) -> str:
    if not isinstance(value, dict):
        x = _number(value)
        return "" if x is None else metric(x)
    x = _number(value.get("value"))
    if x is None:
        return ""
    lo, hi = _number(value.get("ci_low")), _number(value.get("ci_high"))
    places = _digits(x)
    if lo is None or hi is None:
        return metric(x, places)
    return f"{metric(x, places)} [{metric(lo, places)}, {metric(hi, places)}]"


def cell(value: Any, fmt: str | None = None) -> str:
    """One table cell as text, by the column's format."""
    if value is None:
        return ""
    if fmt == "ci" or (isinstance(value, dict) and "value" in value):
        return _ci(value)
    if isinstance(value, bool):
        return "Yes" if value else "No"
    x = _number(value)
    if x is not None:
        if fmt == "percent":
            return f"{x * 100:.1f}%" if math.isfinite(x) else "n/a"
        if fmt == "currency":
            return f"${x:,.2f}" if math.isfinite(x) else "n/a"
        if fmt == "integer":
            return f"{round(x):,}" if math.isfinite(x) else "n/a"
        if fmt == "text":
            return str(value)
        return metric(x)
    if isinstance(value, str):
        return value
    return str(value)


def _esc(text: str) -> str:
    """Text that is safe inside a table cell."""
    return text.replace("|", "\\|").replace("\r", "").replace("\n", "<br>")


def _table(header: list[str], rows: list[list[str]], right: list[bool] | None = None) -> list[str]:
    right = right or [False] * len(header)
    out = ["| " + " | ".join(_esc(h) for h in header) + " |"]
    out.append("|" + "|".join("---:" if r else "---" for r in right) + "|")
    out.extend("| " + " | ".join(_esc(c) for c in row) + " |" for row in rows)
    return out


def _title(block: dict[str, Any]) -> list[str]:
    return [f"**{block['title']}**", ""] if block.get("title") else []


def _thin(n: int) -> list[int]:
    """Indices to keep when a series of n points is cut to MAX_CHART_ROWS: evenly spaced, both ends."""
    if n <= MAX_CHART_ROWS:
        return list(range(n))
    step = (n - 1) / (MAX_CHART_ROWS - 1)
    return sorted({round(i * step) for i in range(MAX_CHART_ROWS)})


def _cards(block: dict[str, Any]) -> list[str]:
    out = []
    for item in block.get("items") or []:
        hint = f" ({item['hint']})" if item.get("hint") else ""
        out.append(f"- **{item.get('label', '')}:** {cell(item.get('value'))}{hint}")
    return out


def _data_table(block: dict[str, Any]) -> list[str]:
    columns = block.get("columns") or []
    rows = [[cell(row.get(c["key"]), c.get("format")) for c in columns] for row in block.get("rows") or []]
    right = [
        c.get("align") == "right" or (c.get("align") is None and c.get("format") in NUMERIC) for c in columns
    ]
    out = _title(block) + _table([str(c.get("label", c["key"])) for c in columns], rows, right)
    if block.get("caption"):
        out += ["", f"*{block['caption']}*"]
    return out


def _line(block: dict[str, Any]) -> list[str]:
    series = [s for s in block.get("series") or [] if s.get("points")]
    if not series:
        return []
    xs = sorted({p[0] for s in series for p in s["points"]})
    keep = [xs[i] for i in _thin(len(xs))]
    by_series = [{p[0]: p[1] for p in s["points"]} for s in series]
    bands = [{b[0]: (b[1], b[2]) for b in s.get("band") or []} for s in series]

    def value(i: int, x: Any) -> str:
        y = by_series[i].get(x)
        if y is None:
            return ""
        if x in bands[i]:
            lo, hi = bands[i][x]
            return _ci({"value": y, "ci_low": lo, "ci_high": hi})
        return cell(y)

    header = [str(block.get("x_label") or "x")] + [str(s.get("name", "")) for s in series]
    rows = [[cell(x)] + [value(i, x) for i in range(len(series))] for x in keep]
    out = _title(block) + _table(header, rows, [True] * len(header))
    notes = []
    if block.get("y_label"):
        notes.append(f"Values: {block['y_label']}.")
    if len(keep) < len(xs):
        notes.append(f"{len(keep)} of {len(xs)} points shown; the Lab chart has all of them.")
    ref = block.get("reference")
    if isinstance(ref, dict) and _number(ref.get("y")) is not None:
        notes.append(f"Reference line: {ref.get('label', 'reference')} = {cell(ref['y'])}.")
    return out + (["", f"*{' '.join(notes)}*"] if notes else [])


def _bar(block: dict[str, Any]) -> list[str]:
    series = block.get("series") or []
    categories = block.get("categories") or []
    if not series or not categories:
        return []

    def value(s: dict[str, Any], i: int) -> str:
        values, errors = s.get("values") or [], s.get("errors") or []
        if i >= len(values) or values[i] is None:
            return ""
        if i < len(errors) and errors[i]:
            return _ci({"value": values[i], "ci_low": errors[i][0], "ci_high": errors[i][1]})
        return cell(values[i])

    header = [str(block.get("x_label") or "")] + [str(s.get("name", "")) for s in series]
    rows = [[str(c)] + [value(s, i) for s in series] for i, c in enumerate(categories)]
    out = _title(block) + _table(header, rows, [False] + [True] * len(series))
    return out + (["", f"*Values: {block['y_label']}.*"] if block.get("y_label") else [])


def _scatter(block: dict[str, Any]) -> list[str]:
    points = block.get("points") or []
    if not points:
        return []
    labelled = any(p.get("label") for p in points)
    grouped = any(p.get("group") for p in points)
    keep = [points[i] for i in _thin(len(points))]
    header = (["Point"] if labelled else []) + (["Group"] if grouped else [])
    header += [str(block.get("x_label") or "x"), str(block.get("y_label") or "y")]
    rows = [
        ([str(p.get("label", ""))] if labelled else [])
        + ([str(p.get("group", ""))] if grouped else [])
        + [cell(p.get("x")), cell(p.get("y"))]
        for p in keep
    ]
    out = _title(block) + _table(header, rows, [False] * (len(header) - 2) + [True, True])
    if len(keep) < len(points):
        out += ["", f"*{len(keep)} of {len(points)} points shown; the Lab chart has all of them.*"]
    return out


def _note(block: dict[str, Any]) -> list[str]:
    label = TONE_LABEL.get(str(block.get("tone")), "Note")
    lines = str(block.get("text", "")).strip().split("\n")
    return [f"> **{label}.** {lines[0]}"] + [f"> {line}" for line in lines[1:]]


def _kv(block: dict[str, Any]) -> list[str]:
    rows = [[str(r[0]), cell(r[1])] for r in block.get("rows") or [] if len(r) >= 2]
    return _title(block) + _table(["", ""], rows) if rows else []


def _code(block: dict[str, Any]) -> list[str]:
    text = str(block.get("text", "")).rstrip("\n")
    fence = "````" if "```" in text else "```"
    return [f"{fence}{block.get('language') or ''}", text, fence]


RENDERERS = {
    "cards": _cards,
    "table": _data_table,
    "line": _line,
    "bar": _bar,
    "scatter": _scatter,
    "note": _note,
    "kv": _kv,
    "code": _code,
}


def section_markdown(section: dict[str, Any], level: int = 2) -> list[str]:
    out = [f"{'#' * level} {section.get('title', '')}", ""]
    if section.get("text"):
        out += [str(section["text"]).strip(), ""]
    for block in section.get("blocks") or []:
        render = RENDERERS.get(str(block.get("type")))
        lines = render(block) if render else []  # unknown types and product-tile rows are left out
        if lines:
            out += [*lines, ""]
    return out


def to_markdown(doc: dict[str, Any], *, source: str | None = None, sections: list[str] | None = None) -> str:
    """A whole Lab document as Markdown. `sections` keeps only those section ids, in document order."""
    data = doc.get("data") or {}
    out = [f"# {data.get('title') or doc.get('kind', 'Document')}", ""]
    if source:
        when = f" on {str(doc['generated_at'])[:10]}" if doc.get("generated_at") else ""
        out += [f"<!-- Written{when} by `{source}`. Do not edit by hand: regenerate it. -->", ""]
    if data.get("summary"):
        out += [str(data["summary"]).strip(), ""]
    badges = [str(b.get("label")) for b in data.get("badges") or [] if b.get("label")]
    if badges:
        out += [f"*{' · '.join(badges)}*", ""]
    for section in data.get("sections") or []:
        if sections is None or section.get("id") in sections:
            out += section_markdown(section)
    return "\n".join(out).rstrip("\n") + "\n"
