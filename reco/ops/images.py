"""Dead image links (PLAN.md 12.3): ask the image host about a sample of the catalog's photos.

The storefront hotlinks product photos, so a photo that the host has removed shows as a broken tile.
`reco ops check-images` draws a seeded sample of catalog items that have an image URL, asks for the
headers of each (HEAD, no body is downloaded; a ranged GET of one byte where HEAD is refused) and
writes `artifacts/lab/image_links.json` (next to the drift report). The monitor `dead_image_share` reads that file.

What counts:

    alive        the host answered 2xx (after redirects) with an image content type, or with none
    dead         the host answered 4xx or 5xx, or 2xx with a content type that is not an image
    unreachable  no HTTP answer at all (DNS, connection, timeout): says nothing about the link

The share is dead / (alive + dead). If fewer than half of the sampled links got an answer the check
itself failed (no network), and the monitor reports "no data" instead of an alarm.

The check is polite on purpose: a small sample, a handful of connections, one request per link. It
is run by hand or by a scheduled job, never by the API process.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from reco import config

REPORT = "image_links.json"
ALIVE, DEAD, UNREACHABLE = "alive", "dead", "unreachable"
USER_AGENT = "recommendstore-link-check/1.0"

Probe = Callable[[str], tuple[int | None, str]]  # url -> (final status or None, content type)


def report_path(root: Path | None = None) -> Path:
    return Path(root or config.ARTIFACTS / "lab") / REPORT


def sample_items(urls: Sequence[str], n: int, seed: int = 0) -> list[int]:
    """Item indices of a seeded sample of `n` items that have an image URL (all of them if fewer)."""
    have = np.flatnonzero(np.fromiter((bool(u) for u in urls), dtype=bool, count=len(urls)))
    if len(have) <= n:
        return have.tolist()
    return sorted(np.random.default_rng(seed).choice(have, size=n, replace=False).tolist())


def classify(status: int | None, content_type: str) -> str:
    if status is None:
        return UNREACHABLE
    if 200 <= status < 300:
        kind = content_type.split(";", 1)[0].strip().lower()
        return ALIVE if not kind or kind.startswith("image/") else DEAD
    return DEAD


def http_probe(timeout: float = 8.0) -> tuple[Probe, Callable[[], None]]:
    """A probe over one shared HTTP client, and the function that closes the client."""
    import httpx

    client = httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        headers={"user-agent": USER_AGENT, "accept": "image/*"},
        limits=httpx.Limits(max_connections=8, max_keepalive_connections=8),
    )

    def probe(url: str) -> tuple[int | None, str]:
        try:
            resp = client.head(url)
            if resp.status_code in (403, 405, 501):  # some hosts refuse HEAD: ask for one byte instead
                resp = client.get(url, headers={"range": "bytes=0-0"})
            return resp.status_code, resp.headers.get("content-type", "")
        except httpx.HTTPError:
            return None, ""

    return probe, client.close


def check(items: Iterable[int], urls: Sequence[str], probe: Probe, workers: int = 4) -> list[dict[str, Any]]:
    """One row per checked item: its index, the status the host gave and the verdict."""
    items = [int(i) for i in items]

    def one(item: int) -> dict[str, Any]:
        status, content_type = probe(urls[item])
        return {"item": item, "status": status, "verdict": classify(status, content_type)}

    if workers <= 1:
        return [one(i) for i in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, items))


def build_report(
    rows: Sequence[dict[str, Any]], n_with_image: int, n_items: int, seed: int, dataset_version: str = ""
) -> dict[str, Any]:
    verdicts = Counter(r["verdict"] for r in rows)
    answered = verdicts[ALIVE] + verdicts[DEAD]
    statuses = Counter("none" if r["status"] is None else str(r["status"]) for r in rows)
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset_version": dataset_version,
        "catalog_items": int(n_items),
        "items_with_image": int(n_with_image),
        "items_without_image": int(n_items - n_with_image),
        "sampled": len(rows),
        "seed": int(seed),
        "alive": verdicts[ALIVE],
        "dead": verdicts[DEAD],
        "unreachable": verdicts[UNREACHABLE],
        "answered": answered,
        "dead_share": (verdicts[DEAD] / answered) if answered else None,
        "by_status": dict(sorted(statuses.items())),
        # item indices only (no URLs): enough to look the products up, nothing of the dataset copied
        "dead_items": sorted(r["item"] for r in rows if r["verdict"] == DEAD)[:50],
        "what": "HEAD request per sampled image URL (one-byte ranged GET where HEAD is refused); "
        "dead = 4xx, 5xx or a non-image answer; share = dead / answered",
    }


def store(report: dict[str, Any], root: Path | None = None) -> Path:
    path = report_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    return path


def load(root: Path | None = None) -> dict[str, Any] | None:
    path = report_path(root)
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return doc if isinstance(doc, dict) else None
