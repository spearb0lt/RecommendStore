"""Champion and challenger: definitions (configs/rollout.yaml), the canary split, the rollback window.

Aliases. The `champion` of a surface is its default policy in configs/policies.yaml. The
`challenger` is named here, per surface, with a mode:

    shadow   the challenger scores a copy of each request after the live slate is built; its slate
             is logged to `events_shadow` and never shown
    canary   a sticky share of visitors is served the challenger; the impression is tagged; a
             rolling window of the challenger's errors and latency turns the canary off
    off      nothing happens

This module holds what needs no database and no web framework, so it can be unit-tested alone:
parsing and validation, the hash that decides who is in the canary, and `HealthWindow`, the
in-process window that trips the rollback. The request-path half is `recoapi.services.rollout`.
"""

from __future__ import annotations

import math
import re
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from reco import config
from reco.experiments.assignment import N_BUCKETS, bucket
from reco.serving.policy import SURFACES

MODES = ("off", "shadow", "canary")
MAX_CANARY_SHARE = 0.5  # above half it is no longer a canary; run an experiment
_SALT = re.compile(r"^[A-Za-z0-9_\-]{0,32}$")


def fixed_order(surface: str) -> bool:
    """Bundle blocks and listings, as for experiments and bandits: the first becomes a priced bundle,
    the second keeps one order across pages and is served by `serve_listing`, which has no rollout hook."""
    spec = SURFACES[surface]
    return spec.kind == "bundles" or spec.scope == "given"


@dataclass(frozen=True)
class Rollback:
    """When a canary turns itself off. Rates are over the last `window` challenger requests and are
    only judged once `min_requests` of them have been seen."""

    min_requests: int = 50
    window: int = 200
    max_error_rate: float = 0.05  # exceptions, fallback slates, and requests the challenger could not serve
    max_p95_ms: float = 150.0  # PLAN.md 10.5

    def to_json(self) -> dict[str, Any]:
        return {
            "min_requests": self.min_requests,
            "window": self.window,
            "max_error_rate": self.max_error_rate,
            "max_p95_ms": self.max_p95_ms,
        }


@dataclass(frozen=True)
class Rollout:
    surface: str
    challenger: str
    mode: str = "off"
    share: float = 0.05  # canary: the share of visitors served the challenger
    sample: float = 1.0  # shadow: the share of eligible requests that are copied to the challenger
    salt: str = ""  # changing it re-draws who is in the canary
    rollback: Rollback = field(default_factory=Rollback)

    @property
    def shadow(self) -> bool:
        return self.mode == "shadow"

    @property
    def canary(self) -> bool:
        return self.mode == "canary"

    def to_json(self) -> dict[str, Any]:
        return {
            "surface": self.surface,
            "challenger": self.challenger,
            "mode": self.mode,
            "share": self.share,
            "sample": self.sample,
            "rollback": self.rollback.to_json(),
        }


@dataclass
class RolloutBook:
    rollouts: dict[str, Rollout] = field(default_factory=dict)  # by surface
    problems: list[str] = field(default_factory=list)  # definitions dropped by a tolerant load
    queue_size: int = 256  # shadow requests waiting for the worker; a full queue drops, never blocks

    def on(self, surface: str) -> Rollout | None:
        found = self.rollouts.get(surface)
        return found if found is not None and found.mode != "off" else None

    @property
    def active(self) -> list[Rollout]:
        return [r for r in self.rollouts.values() if r.mode != "off"]


def _rollback(raw: Any) -> Rollback:
    if raw is None:
        return Rollback()
    if not isinstance(raw, dict):
        raise ValueError("rollback must be a mapping")
    unknown = set(raw) - {"min_requests", "window", "max_error_rate", "max_p95_ms"}
    if unknown:
        raise ValueError(f"rollback: unknown keys {sorted(unknown)}")
    base = Rollback()
    out = Rollback(
        min_requests=int(raw.get("min_requests", base.min_requests)),
        window=int(raw.get("window", base.window)),
        max_error_rate=float(raw.get("max_error_rate", base.max_error_rate)),
        max_p95_ms=float(raw.get("max_p95_ms", base.max_p95_ms)),
    )
    if out.min_requests < 1 or out.window < out.min_requests:
        raise ValueError("rollback: min_requests must be at least 1 and window at least min_requests")
    if not 0.0 <= out.max_error_rate < 1.0:
        raise ValueError("rollback: max_error_rate must be in [0, 1)")
    if not out.max_p95_ms > 0:
        raise ValueError("rollback: max_p95_ms must be positive")
    return out


def _rollout(
    surface: str, raw: dict[str, Any], policies: set[str] | None, defaults: dict[str, str] | None
) -> Rollout:
    if surface not in SURFACES:
        raise ValueError(f"unknown surface {surface!r}")
    unknown = set(raw) - {"challenger", "mode", "share", "sample", "salt", "rollback"}
    if unknown:
        raise ValueError(f"unknown keys {sorted(unknown)}")
    mode = raw.get("mode", "off")
    mode = "off" if mode is False else str(mode)  # YAML reads a bare `off` as the boolean false
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    challenger = raw.get("challenger")
    if not challenger or not isinstance(challenger, str):
        raise ValueError("challenger must name a policy")
    if policies is not None and challenger not in policies:
        raise ValueError(f"challenger names the unknown policy {challenger!r}")
    if mode != "off" and fixed_order(surface):
        raise ValueError(f"surface {surface} is a bundle block or a listing: it has no shadow or canary")
    if mode != "off" and defaults is not None and defaults.get(surface) == challenger:
        raise ValueError(f"the challenger {challenger} already is the champion of {surface}")
    share = float(raw.get("share", 0.05))
    if not 0.0 < share <= MAX_CANARY_SHARE:
        raise ValueError(f"share must be above 0 and at most {MAX_CANARY_SHARE}")
    sample = float(raw.get("sample", 1.0))
    if not 0.0 < sample <= 1.0:
        raise ValueError("sample must be above 0 and at most 1")
    salt = str(raw.get("salt", ""))
    if not _SALT.match(salt):
        raise ValueError("salt must be at most 32 letters, digits, '_' or '-'")
    return Rollout(
        surface=surface,
        challenger=challenger,
        mode=mode,
        share=share,
        sample=sample,
        salt=salt,
        rollback=_rollback(raw.get("rollback")),
    )


def parse_rollouts(
    doc: dict[str, Any] | None,
    policies: set[str] | None = None,
    defaults: dict[str, str] | None = None,
    strict: bool = True,
) -> RolloutBook:
    """Build the book from the parsed YAML. `policies` are the known policy ids and `defaults` the
    champion per surface; either may be left out, and then that check is skipped. `strict` raises on
    the first bad definition; otherwise a bad one is dropped and reported in `problems`, so a typo
    never takes serving down."""
    book = RolloutBook()
    doc = doc or {}
    shadow = doc.get("shadow") or {}
    try:
        size = int(shadow.get("queue_size", book.queue_size)) if isinstance(shadow, dict) else -1
        if size < 1 or size > 100_000:
            raise ValueError("shadow.queue_size must be between 1 and 100000")
        book.queue_size = size
    except (TypeError, ValueError) as exc:
        if strict:
            raise ValueError(f"rollout: {exc}") from exc
        book.problems.append(f"shadow: {exc}")
    entries = doc.get("rollouts") or {}
    if not isinstance(entries, dict):
        if strict:
            raise ValueError("rollout: `rollouts` must be a mapping of surface to definition")
        book.problems.append("rollouts: must be a mapping of surface to definition")
        return book
    for surface, raw in entries.items():
        try:
            if not isinstance(raw, dict):
                raise ValueError("a rollout is a mapping")
            book.rollouts[str(surface)] = _rollout(str(surface), raw, policies, defaults)
        except (TypeError, ValueError) as exc:
            if strict:
                raise ValueError(f"rollout {surface}: {exc}") from exc
            book.problems.append(f"{surface}: {exc}")
    return book


def load_rollouts(
    path: Path | None = None,
    policies: set[str] | None = None,
    defaults: dict[str, str] | None = None,
    strict: bool = True,
) -> RolloutBook:
    path = Path(path or config.CONFIGS / "rollout.yaml")
    if not path.is_file():
        return RolloutBook()
    return parse_rollouts(yaml.safe_load(path.read_text(encoding="utf-8")), policies, defaults, strict)


# ------------------------------------------------------------------ who is in the canary


def in_canary(rollout: Rollout, visitor_id: str) -> bool:
    """Sticky: a pure function of visitor, surface and salt, the same hash the experiments use. A
    visitor keeps their side for as long as share and salt stay the same; raising the share only
    moves visitors from champion to challenger, never back."""
    b = bucket(visitor_id, f"rollout:{rollout.surface}", rollout.salt, "canary")
    return b < round(rollout.share * N_BUCKETS)


# ------------------------------------------------------------------ the rollback window


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile, q in (0, 1]. No interpolation: the answer is a latency that happened."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))]


class HealthWindow:
    """The last `window` challenger requests of one surface, and whether the canary has tripped.

    `record` is called once per challenger request with whether it failed and how long the engine
    took. Once at least `min_requests` are in the window, an error rate above `max_error_rate` or a
    p95 latency above `max_p95_ms` trips the window. A tripped window stays tripped until `reset`:
    a canary that failed is not retried on its own. Thread-safe; state lives in the process, so
    each serving process judges its own traffic and a restart clears it.
    """

    def __init__(self, thresholds: Rollback) -> None:
        self.thresholds = thresholds
        self._rows: deque[tuple[bool, float]] = deque(maxlen=thresholds.window)
        self._lock = threading.Lock()
        self.tripped: str | None = None  # the reason, once tripped
        self.total = 0
        self.errors = 0

    def record(self, error: bool, latency_ms: float) -> str | None:
        """Add one request. Returns the reason if this request tripped the window, else None."""
        with self._lock:
            self.total += 1
            self.errors += int(error)
            self._rows.append((bool(error), float(latency_ms)))
            if self.tripped is not None:
                return None
            reason = self._judge()
            if reason is not None:
                self.tripped = reason
            return reason

    def _judge(self) -> str | None:
        t = self.thresholds
        n = len(self._rows)
        if n < t.min_requests:
            return None
        rate = sum(e for e, _ in self._rows) / n
        if rate > t.max_error_rate:
            return f"error rate {rate:.1%} over the last {n} requests is above {t.max_error_rate:.1%}"
        p95 = percentile([ms for _, ms in self._rows], 0.95)
        if p95 > t.max_p95_ms:
            return f"p95 latency {p95:.0f} ms over the last {n} requests is above {t.max_p95_ms:g} ms"
        return None

    def reset(self) -> None:
        with self._lock:
            self._rows.clear()
            self.tripped = None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            n = len(self._rows)
            latencies = [ms for _, ms in self._rows]
            return {
                "requests": self.total,
                "errors": self.errors,
                "in_window": n,
                "error_rate": sum(e for e, _ in self._rows) / n if n else None,
                "p95_ms": percentile(latencies, 0.95) if n else None,
                "tripped": self.tripped,
            }


def promotion_edit(surface: str, champion: str, challenger: str) -> str:
    """The exact edit that makes the challenger the champion, as text for a human to apply."""
    return "\n".join(
        [
            "configs/policies.yaml, under `surfaces:`",
            f"-  {surface}: {champion}",
            f"+  {surface}: {challenger}",
            "",
            f"configs/rollout.yaml, under `rollouts: {surface}:`",
            "   set `mode: off` (or name the next challenger): a challenger that equals the champion is",
            "   rejected at load, and the rollout for this surface is then dropped with a warning.",
        ]
    )
