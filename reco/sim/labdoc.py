"""Builders for Lab documents (docs/lab-documents.md), shared by the simulator, OPE and bandit reports.

Every document written through `write_doc` carries the "Simulated data" badge unless the caller says
the document holds no simulated result, so a simulated number cannot reach the Lab unlabelled.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from reco import config
from reco.sim import SIMULATED_LABEL

LAB_DIR = config.ARTIFACTS / "lab"
SIMULATED_BADGE = {"label": SIMULATED_LABEL, "tone": "warning"}


def _clean(x: Any) -> Any:
    """Make a value JSON-safe: NumPy scalars to Python, NaN and infinity to None."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        try:
            x = x.item()
        except (ValueError, AttributeError):
            return _clean(list(x))
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def section(id: str, title: str, text: str, blocks: list[dict[str, Any]]) -> dict[str, Any]:
    return {"id": id, "title": title, "text": text, "blocks": blocks}


def cards(items: list[tuple[str, Any] | tuple[str, Any, str] | tuple[str, Any, str, str]]) -> dict[str, Any]:
    out = []
    for it in items:
        card: dict[str, Any] = {"label": it[0], "value": it[1]}
        if len(it) > 2 and it[2]:
            card["hint"] = it[2]
        if len(it) > 3:
            card["tone"] = it[3]
        out.append(card)
    return {"type": "cards", "items": out}


def table(
    columns: list[tuple[str, str, str]], rows: list[dict[str, Any]], title: str = "", caption: str = ""
):
    """`columns` are (key, label, format); numeric formats are right-aligned."""
    cols = [
        {"key": k, "label": label, "format": fmt, "align": "left" if fmt == "text" else "right"}
        for k, label, fmt in columns
    ]
    block: dict[str, Any] = {"type": "table", "columns": cols, "rows": rows}
    if title:
        block["title"] = title
    if caption:
        block["caption"] = caption
    return block


def ci(value: float, low: float, high: float) -> dict[str, float]:
    return {"value": value, "ci_low": low, "ci_high": high}


def line(
    title: str,
    x_label: str,
    y_label: str,
    series: list[dict[str, Any]],
    log_x: bool = False,
    reference: tuple[float, str] | None = None,
) -> dict[str, Any]:
    block: dict[str, Any] = {
        "type": "line",
        "title": title,
        "x_label": x_label,
        "y_label": y_label,
        "series": series,
        "log_x": log_x,
    }
    if reference is not None:
        block["reference"] = {"y": reference[0], "label": reference[1]}
    return block


def series(
    name: str, xs: list[float], ys: list[float], lo: list[float] | None = None, hi: list[float] | None = None
):
    out: dict[str, Any] = {"name": name, "points": [[x, y] for x, y in zip(xs, ys, strict=True)]}
    if lo is not None and hi is not None:
        out["band"] = [[x, a, b] for x, a, b in zip(xs, lo, hi, strict=True)]
    return out


def bar(
    title: str,
    y_label: str,
    categories: list[str],
    bars: list[dict[str, Any]],
    x_label: str = "",
    horizontal=False,
) -> dict[str, Any]:
    block: dict[str, Any] = {
        "type": "bar",
        "title": title,
        "y_label": y_label,
        "categories": categories,
        "series": bars,
        "horizontal": horizontal,
    }
    if x_label:
        block["x_label"] = x_label
    return block


def note(text: str, tone: str = "info") -> dict[str, Any]:
    return {"type": "note", "tone": tone, "text": text}


def kv(rows: list[tuple[str, Any]], title: str = "") -> dict[str, Any]:
    block: dict[str, Any] = {"type": "kv", "rows": [[a, b] for a, b in rows]}
    if title:
        block["title"] = title
    return block


def code(text: str, language: str = "text") -> dict[str, Any]:
    return {"type": "code", "language": language, "text": text}


def write_doc(
    kind: str,
    title: str,
    summary: str,
    sections: list[dict[str, Any]],
    badges: list[dict[str, str]] | None = None,
    simulated: bool = True,
    out_dir: Path | None = None,
) -> Path:
    """Write artifacts/lab/<kind>.json. A simulated document always gets the "Simulated data" badge."""
    badges = list(badges or [])
    if simulated and not any(b.get("label") == SIMULATED_LABEL for b in badges):
        badges.insert(0, dict(SIMULATED_BADGE))
    doc = {
        "kind": kind,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data": {"title": title, "summary": summary, "badges": badges, "sections": sections},
    }
    out_dir = Path(out_dir or LAB_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{kind}.json"
    path.write_text(json.dumps(_clean(doc), indent=1, allow_nan=False), encoding="utf-8")
    return path
