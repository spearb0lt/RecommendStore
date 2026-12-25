"""Recommender monitors, read from the event log (PLAN.md 12.3).

`compute` reads the impression and outcome tables over a time window and returns one `Reading` per
monitor, policy and surface (definitions and thresholds: `reco.ops.monitors`, configs/monitors.yaml).
`current` caches the result: the monitors are recomputed at most every `refresh_seconds`, by
whoever asks first after that, and never in a recommendation request.

Two readers:

    /metrics   a Prometheus collector registered once per process. When the endpoint renders the
               registry the collector asks `current` and exports reco_monitor_value, _state and
               _samples. `attach` binds the collector to the application state; it is a dictionary
               lookup, so `recs.serve` and the Lab can call it freely.
    the Lab    the live document `monitors`, and a short block in the `health` document.

Rows of crawlers and internal requests never count. Simulated visitors count only when
configs/monitors.yaml says so (`traffic`), and the Lab document then carries a badge.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from prometheus_client import REGISTRY
from prometheus_client.core import GaugeMetricFamily
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from reco.ops import images
from reco.ops import monitors as M
from reco.ops.measure import resident_mb
from reco.ops.memory import model_mb
from reco.ops.monitors import MonitorConfig, Reading
from recoapi.models import Impression, Outcome
from recoapi.services import experiments, rollout
from recoapi.state import AppState

log = logging.getLogger("recoapi.monitors")

CONFIG = "monitors_config"  # key in AppState.extras; tests put their own MonitorConfig there
CACHE = "monitors_cache"
OK_FLAG = "monitors_refresh_ok"
SIZES = "monitors_model_mb"  # model name -> (id of the loaded object, its size in MB)
POPULARITY = "monitors_popularity"
_LOCK = threading.Lock()  # one refresh at a time; everyone else reads the last snapshot
_ATTACH = threading.Lock()


@dataclass
class Snapshot:
    readings: list[Reading]
    at: datetime
    window_start: datetime
    scanned: int  # impressions whose slates were read
    truncated: bool  # the window held more impressions than max_rows
    seconds: float  # how long the computation took
    mono: float = field(default_factory=time.monotonic)

    @property
    def age(self) -> float:
        return time.monotonic() - self.mono


def config(state: AppState) -> MonitorConfig:
    """Thresholds, loaded once per process. A file that does not validate is reported and the
    defaults are used: monitoring with default thresholds beats no monitoring."""
    found = state.extras.get(CONFIG)
    if found is None:
        try:
            found = M.load_config()
        except Exception as exc:
            log.warning("configs/monitors.yaml was not used (%s); default thresholds apply", exc)
            found = MonitorConfig()
        override = getattr(state.settings, "reco_monitor_traffic", "").strip()
        if override in ("real", "simulated", "all"):
            found = dataclasses.replace(found, traffic=override)
        elif override:
            log.warning("RECO_MONITOR_TRAFFIC must be real, simulated or all; the file's setting is used")
        state.extras[CONFIG] = found
    return found


def _traffic(table: Any, cfg: MonitorConfig) -> list[Any]:
    conds = [table.is_bot.is_(False), table.is_internal.is_(False)]
    if cfg.traffic == "real":
        conds.append(table.is_simulated.is_(False))
    elif cfg.traffic == "simulated":
        conds.append(table.is_simulated.is_(True))
    return conds


def _accumulator(state: AppState) -> M.Accumulator:
    cached = state.extras.get(POPULARITY)
    if cached is None:
        cat = state.catalog
        # cold: fewer than reco.serving.catalog.NEW_ITEM_MAX_TRAIN interactions in the training period
        cached = state.extras[POPULARITY] = (M.popularity_percentiles(cat.n_train), cat.is_new)
    return M.Accumulator(*cached)


def compute(db: Session, state: AppState, now: datetime | None = None) -> Snapshot:
    """Every monitor, from the database as it is now."""
    t0 = time.perf_counter()
    cfg = config(state)
    now = now or datetime.now(UTC)
    since = now - timedelta(hours=cfg.window_hours)
    before = since - timedelta(hours=cfg.window_hours)
    acc = _accumulator(state)
    imp = Impression
    for previous, lo, hi in ((False, since, now), (True, before, since)):
        window = [imp.ts > lo, imp.ts <= hi, *_traffic(imp, cfg)]
        counts = db.execute(
            select(imp.policy_id, imp.surface, func.count())
            .where(*window)
            .group_by(imp.policy_id, imp.surface)
        )
        for policy, surface, n in counts:
            acc.count(policy, surface, int(n), previous)
        acted = db.execute(
            select(
                imp.policy_id, imp.surface, Outcome.event_type, func.count(func.distinct(Outcome.request_id))
            )
            .join(imp, Outcome.request_id == imp.request_id)
            .where(*window, Outcome.is_bot.is_(False), Outcome.event_type.in_(("click", "add_to_cart")))
            .group_by(imp.policy_id, imp.surface, Outcome.event_type)
        )
        for policy, surface, event_type, n in acted:
            acc.outcomes(policy, surface, event_type, int(n), previous)
    scan = db.execute(
        select(imp.policy_id, imp.surface, imp.slate, imp.fallback_used, imp.latency_ms)
        .where(imp.ts > since, imp.ts <= now, *_traffic(imp, cfg))
        .order_by(imp.ts.desc())
        .limit(cfg.max_rows)
    )
    for policy, surface, slate, fallback_used, latency_ms in scan:
        acc.impression(policy, surface, slate or [], bool(fallback_used), float(latency_ms or 0.0))
    readings = M.evaluate(acc, cfg)
    total = sum(c.impressions for c in acc.cells.values())

    # sample-ratio check of every running experiment (the experiments' own test and threshold)
    exposures = None
    for exp in experiments.book(state).experiments.values():
        if not exp.running:
            continue
        if exposures is None:
            exposures = experiments.exposure_counts(db, simulated=cfg.traffic == "simulated")
        names = list(exp.expected_shares)
        seen = exposures.get(exp.id, {})
        readings.append(
            M.srm_reading(exp.id, [seen.get(n, 0) for n in names], [exp.expected_shares[n] for n in names])
        )

    # champion / challenger health
    rollouts = rollout.status(state)
    if any(r["mode"] == "shadow" for r in rollouts):
        found = rollout.worker(state, create=False)
        shadows = rollout.shadow_health(db, since)
        for r in rollouts:  # a shadow with nothing logged still gets a reading
            if r["mode"] == "shadow":
                shadows.setdefault(r["surface"], {"n": 0, "error_rate": None, "challenger": r["challenger"]})
        readings += M.shadow_readings(shadows, found.snapshot() if found is not None else None, cfg)
    readings += M.canary_readings(rollouts)

    # the stored drift report, if one has been generated
    readings.append(M.drift_reading(_stored(state, "drift.json")))

    # memory: this process, and the models each policy holds; the stored image-link check
    readings += M.memory_readings(resident_mb(), policy_memory(state), cfg)
    readings.append(M.image_reading(images.load(state.lab_dir), cfg))
    return Snapshot(
        readings=readings,
        at=now,
        window_start=since,
        scanned=acc.scanned,
        truncated=total > acc.scanned,
        seconds=time.perf_counter() - t0,
    )


def policy_memory(state: AppState) -> dict[str, dict[str, Any]]:
    """Per policy: MB of array data in the models it names that are in memory now, and how many of
    them that is. A model is sized once and remembered until another object takes its name."""
    cache: dict[str, tuple[int, float]] = state.extras.setdefault(SIZES, {})
    sizes: dict[str, float] = {}
    for name, model in state.engine.models.loaded().items():
        hit = cache.get(name)
        if hit is None or hit[0] != id(model):
            hit = cache[name] = (id(model), model_mb(model))
        sizes[name] = hit[1]
    out: dict[str, dict[str, Any]] = {}
    for policy in state.engine.book.policies.values():
        names = list(dict.fromkeys(policy.models))
        have = [n for n in names if n in sizes]
        out[policy.id] = {"mb": sum(sizes[n] for n in have), "loaded": len(have), "models": len(names)}
    return out


def _stored(state: AppState, name: str) -> dict[str, Any] | None:
    path = state.lab_dir / name
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return doc if isinstance(doc, dict) else None


def current(state: AppState, db: Session | None = None, force: bool = False) -> Snapshot | None:
    """The last snapshot, recomputed if it is older than `refresh_seconds`. Returns the stale one
    (or None) if another thread is refreshing or the computation fails; it never raises."""
    cfg = config(state)
    entry: Snapshot | None = state.extras.get(CACHE)
    if entry is not None and not force and entry.age < cfg.refresh_seconds:
        return entry
    if not _LOCK.acquire(blocking=entry is None):
        return entry
    try:
        if db is not None:
            with db.begin_nested():  # a failed query must not poison the caller's transaction
                snap = compute(db, state)
        else:
            with state.db() as own:
                snap = compute(own, state)
                own.rollback()
    except Exception as exc:
        log.warning("monitors were not refreshed: %s", type(exc).__name__)
        state.extras[OK_FLAG] = False
        return entry
    finally:
        _LOCK.release()
    state.extras[CACHE] = snap
    state.extras[OK_FLAG] = True
    return snap


# ------------------------------------------------------------------ /metrics


class MonitorCollector:
    """Exports the last snapshot when the registry is rendered. Refreshing is `current`'s business:
    a scrape triggers at most one recomputation per `refresh_seconds`."""

    def __init__(self) -> None:
        self.state: AppState | None = None

    def describe(self) -> list[Any]:
        return []  # nothing to declare up front; the families are built at collect time

    def collect(self):
        state = self.state
        if state is None:
            return
        snap = current(state)
        value = GaugeMetricFamily("reco_monitor_value", M.METRICS["reco_monitor_value"], labels=M.LABELS)
        status = GaugeMetricFamily("reco_monitor_state", M.METRICS["reco_monitor_state"], labels=M.LABELS)
        samples = GaugeMetricFamily(
            "reco_monitor_samples", M.METRICS["reco_monitor_samples"], labels=M.LABELS
        )
        for r in snap.readings if snap is not None else ():
            labels = r.labels()
            if r.value is not None:
                value.add_metric(labels, float(r.value))
            status.add_metric(labels, M.STATE_VALUE[r.state])
            samples.add_metric(labels, r.samples)
        yield value
        yield status
        yield samples
        if snap is not None:
            yield GaugeMetricFamily(
                "reco_monitor_age_seconds", M.METRICS["reco_monitor_age_seconds"], value=round(snap.age, 1)
            )
        yield GaugeMetricFamily(
            "reco_monitor_refresh_ok",
            M.METRICS["reco_monitor_refresh_ok"],
            value=1.0 if state.extras.get(OK_FLAG, snap is not None) else 0.0,
        )


_collector = MonitorCollector()
_registered = False


def attach(state: AppState) -> None:
    """Point the collector at this application state and register it with the default registry
    (once per process). Cheap enough for the request path: it computes nothing."""
    global _registered
    if _collector.state is state:
        return
    with _ATTACH:
        _collector.state = state
        if not _registered:
            REGISTRY.register(_collector)
            _registered = True


# ------------------------------------------------------------------ the Lab


def _pct(x: float) -> str:
    return f"{x:.2%}"


_FORMAT = {
    "latency_p95_ms": lambda x: f"{x:.1f} ms",
    "fallback_rate": _pct,
    "ctr": _pct,
    "atc_rate": _pct,
    "coverage": _pct,
    "popularity_percentile": lambda x: f"{x:.3f}",
    "cold_item_share": _pct,
    "min_propensity": lambda x: f"{x:.3g}",
    "ess_ratio": _pct,
    "srm_p_value": lambda x: f"{x:.4f}",
    "shadow_error_rate": _pct,
    "shadow_drop_rate": _pct,
    "canary_rolled_back": lambda x: "yes" if x else "no",
    "drift_features_in_alarm": lambda x: f"{x:.0f}",
    "process_resident_mb": lambda x: f"{x:,.0f} MB",
    "policy_model_mb": lambda x: f"{x:,.1f} MB",
    "dead_image_share": _pct,
}
_DEFINITIONS = [
    ["latency_p95_ms", "Per policy. 95th percentile of the engine time logged with each impression."],
    ["fallback_rate", "Per policy. Share of impressions that the fallback policy had to top up."],
    [
        "ctr",
        "Per policy and surface. Impressions with at least one click / impressions. Alarm: a relative "
        "drop against the window before this one.",
    ],
    ["atc_rate", "As ctr, for add-to-cart."],
    ["coverage", "Per policy. Distinct items served / items in the catalog."],
    [
        "popularity_percentile",
        "Per policy. Mean popularity percentile of the served items, from training-period "
        "interaction counts; 1 is the most popular item. Alarm: the slates collapse onto the head.",
    ],
    [
        "cold_item_share",
        "Whole store. Share of served slots filled by a cold item: one with fewer than five "
        "interactions in the training period (the catalog's own definition of a new item).",
    ],
    [
        "min_propensity",
        "Per policy and surface. Smallest propensity logged for a sampled slot. Too small and "
        "inverse-propensity estimates are dominated by single impressions.",
    ],
    [
        "ess_ratio",
        "Per policy and surface. Kish's effective sample size of the weights 1 / propensity at position 0, "
        "divided by the number of impressions: the weights of a uniform-random target policy, so it is small by "
        "design (about 0.024 under the shipped rail exploration).",
    ],
    [
        "srm_p_value",
        "Per running experiment. Chi-square test of the exposure counts against the configured split.",
    ],
    [
        "shadow_error_rate",
        "Per shadowed surface. Shadow requests that raised, or that the challenger could not serve.",
    ],
    ["shadow_drop_rate", "This process. Shadow requests dropped because the queue was full."],
    ["canary_rolled_back", "Per canary. Whether the canary has turned itself off in this process."],
    ["drift_features_in_alarm", "Features in alarm in the stored drift report (the Drift page)."],
    [
        "process_resident_mb",
        "This process. Its resident memory when the monitors were computed (on Windows the working set, "
        "which the system can trim while the process is idle).",
    ],
    [
        "policy_model_mb",
        "Per policy. MB of array data held by the models the policy uses that are in memory: what the policy "
        "would need if it were served alone. A lower bound (memory inside ONNX Runtime, FAISS or LightGBM is "
        "not visible), and a model shared by two policies counts in both.",
    ],
    [
        "dead_image_share",
        "Whole catalog, from the stored link check (reco ops check-images): image links the host answered "
        "with an error or with something that is not an image / links that got an answer, in a seeded sample.",
    ],
]


def _row(r: Reading) -> dict[str, Any]:
    return {
        "monitor": r.monitor,
        "policy": r.policy or "all",
        "scope": r.experiment or r.surface or "all",
        "value": "n/a" if r.value is None else _FORMAT.get(r.monitor, lambda x: f"{x:.4g}")(r.value),
        "samples": r.samples,
        "threshold": r.threshold,
        "state": r.state,
        "detail": r.detail,
    }


_COLUMNS = [
    {"key": "monitor", "label": "Monitor", "format": "text", "align": "left"},
    {"key": "policy", "label": "Policy", "format": "text", "align": "left"},
    {"key": "scope", "label": "Surface or experiment", "format": "text", "align": "left"},
    {"key": "value", "label": "Value", "format": "text", "align": "right"},
    {"key": "samples", "label": "Samples", "format": "integer", "align": "right"},
    {"key": "threshold", "label": "Threshold", "format": "text", "align": "left"},
    {"key": "state", "label": "State", "format": "text", "align": "left"},
    {"key": "detail", "label": "Detail", "format": "text", "align": "left"},
]


def lab_doc(db: Session, state: AppState) -> dict[str, Any]:
    """The `data` of the live Lab document `monitors` (docs/lab-documents.md)."""
    attach(state)
    cfg = config(state)
    snap = current(state, db)
    sections: list[dict[str, Any]] = []
    badges = [{"label": f"Last {cfg.window_hours:g} hours", "tone": "neutral"}]
    if cfg.traffic != "real":
        badges.append(
            {
                "label": "Simulated data" if cfg.traffic == "simulated" else "Includes simulated data",
                "tone": "warning",
            }
        )
    if snap is None:
        summary = "The monitors could not be computed (the database did not answer)."
        sections.append(
            {
                "id": "status",
                "title": "Status",
                "text": "",
                "blocks": [{"type": "note", "tone": "danger", "text": summary}],
            }
        )
    else:
        counts = M.summarise(snap.readings)
        summary = (
            f"{len(snap.readings)} readings over the last {cfg.window_hours:g} hours: {counts[M.ALARM]} in alarm, "
            f"{counts[M.OK]} ok, {counts[M.NO_DATA]} without enough data to judge."
        )
        order = {M.ALARM: 0, M.OK: 1, M.NO_DATA: 2}
        rows = [
            _row(r)
            for r in sorted(snap.readings, key=lambda r: (order[r.state], r.monitor, r.policy, r.surface))
        ]
        blocks: list[dict[str, Any]] = [
            {
                "type": "cards",
                "items": [
                    {
                        "label": "In alarm",
                        "value": str(counts[M.ALARM]),
                        "tone": "danger" if counts[M.ALARM] else "success",
                    },
                    {"label": "Ok", "value": str(counts[M.OK])},
                    {
                        "label": "No data",
                        "value": str(counts[M.NO_DATA]),
                        "hint": f"fewer than {cfg.min_impressions:,} impressions",
                    },
                    {
                        "label": "Impressions read",
                        "value": f"{snap.scanned:,}",
                        "hint": "most recent first" if snap.truncated else None,
                    },
                    {
                        "label": "Computed",
                        "value": snap.at.strftime("%H:%M:%S UTC"),
                        "hint": f"at most every {cfg.refresh_seconds:g} s",
                    },
                ],
            },
            {
                "type": "note",
                "tone": "warning",
                "text": 'A portfolio store has a handful of visitors, so most monitors say "no data". That is the '
                "honest reading: a rate over a few impressions is not evidence of anything. Crawlers and internal "
                "requests are never counted"
                + (
                    "."
                    if cfg.traffic == "real"
                    else f"; this deployment counts {cfg.traffic} traffic, which includes simulated visitors."
                ),
            },
            {"type": "table", "title": "All readings, alarms first", "columns": _COLUMNS, "rows": rows},
        ]
        if snap.truncated:
            blocks.insert(
                2,
                {
                    "type": "note",
                    "tone": "info",
                    "text": f"The window holds more impressions than max_rows ({cfg.max_rows:,}). Rates (ctr, atc_rate) "
                    "count all of them; the slate statistics read the most recent ones only.",
                },
            )
        sections.append(
            {
                "id": "status",
                "title": "Status",
                "text": "Computed from the impression and outcome tables. The same readings are exported on /metrics as "
                "reco_monitor_value, reco_monitor_state and reco_monitor_samples.",
                "blocks": blocks,
            }
        )
        try:
            with db.begin_nested():
                sections.append(rollout.lab_section(db, state, snap.window_start))
        except Exception as exc:
            log.warning("rollout section skipped: %s", type(exc).__name__)
    sections.append(
        {
            "id": "definitions",
            "title": "What each monitor measures",
            "text": "Thresholds are in configs/monitors.yaml. Formulas and sources are in docs/mlops.md.",
            "blocks": [
                {"type": "kv", "rows": _DEFINITIONS},
            ],
        }
    )
    return {"title": "Monitors", "summary": summary, "badges": badges, "sections": sections}


def health_block(state: AppState) -> dict[str, Any] | None:
    """A row of tiles for the `health` document: how many monitors are in which state."""
    attach(state)
    snap = current(state)
    if snap is None:
        return None
    counts = M.summarise(snap.readings)
    return {
        "type": "cards",
        "items": [
            {
                "label": "Monitors in alarm",
                "value": str(counts[M.ALARM]),
                "tone": "danger" if counts[M.ALARM] else "success",
                "hint": "see the Monitors page",
            },
            {"label": "Monitors ok", "value": str(counts[M.OK])},
            {"label": "Monitors without data", "value": str(counts[M.NO_DATA])},
        ],
    }


__all__ = ["Snapshot", "attach", "compute", "config", "current", "health_block", "lab_doc"]
