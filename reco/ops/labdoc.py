"""Writing Lab documents (docs/lab-documents.md) for the operations pages."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from reco import config

LAB_DIR = config.ARTIFACTS / "lab"


def clean(x: Any) -> Any:
    """JSON-safe: NumPy scalars to Python, NaN and infinity to None."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        try:
            x = x.item()
        except (ValueError, AttributeError):
            return clean(list(x))
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def stamp() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def document(kind: str, data: dict[str, Any], generated_at: str | None = None) -> dict[str, Any]:
    return {"kind": kind, "generated_at": generated_at or stamp(), "data": data}


def write_document(doc: dict[str, Any], out_dir: Path | None = None) -> Path:
    """Write <out_dir>/<kind>.json (artifacts/lab by default, which is gitignored)."""
    out_dir = Path(out_dir or LAB_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{doc['kind']}.json"
    path.write_text(json.dumps(clean(doc), indent=1, allow_nan=False), encoding="utf-8", newline="\n")
    return path


def col(key: str, label: str, fmt: str = "text", align: str | None = None) -> dict[str, str]:
    return {
        "key": key,
        "label": label,
        "format": fmt,
        "align": align or ("left" if fmt == "text" else "right"),
    }
