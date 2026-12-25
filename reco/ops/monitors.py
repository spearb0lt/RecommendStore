"""Recommender monitors (PLAN.md 12.3): definitions, thresholds and states.

Each monitor turns numbers aggregated from the event log into a `Reading` with one of three
states: `ok`, `alarm`, or `no data` (too few impressions to judge, or nothing to judge at all).
This module is pure: `Accumulator` is fed impressions and outcome counts by whoever reads the
database (`recoapi.services.monitors`), and `evaluate` applies configs/monitors.yaml.

    latency_p95_ms          per policy: p95 of the engine time logged with each impression
    fallback_rate           per policy: share of impressions whose slate the policy could not fill itself
    ctr, atc_rate           per policy and surface: impressions with a click (an add to cart) over
                            impressions; alarm on a relative drop against the previous window
    coverage                per policy: distinct items served / catalog size
    popularity_percentile   per policy: mean popularity percentile of the served items (1 = the most
                            popular item of the training period)
    cold_item_share         whole store: share of served slots filled by a cold item
    min_propensity          per policy and surface: the smallest propensity logged for a sampled slot
    ess_ratio               per policy and surface: Kish's effective sample size of the weights
                            1 / propensity at position 0, divided by the number of impressions. These
                            are the weights of a uniform-random target policy, the generic hard case;
                            under the shipped rail exploration the expected ratio is about 0.024
    srm_p_value             per running experiment: the sample-ratio check of reco.experiments.stats
    shadow_error_rate       per shadowed surface: shadow requests that failed or fell back to another policy
    shadow_drop_rate        this process: shadow requests dropped because the queue was full
    canary_rolled_back      per canary surface: 1 when the canary has turned itself off
    drift_features_in_alarm the stored drift report: how many features crossed their threshold
    process_resident_mb     this process: its resident memory, measured when the monitors are computed
    policy_model_mb         per policy: MB of array data held by the loaded models the policy uses
                            (reco.ops.memory; a lower bound, and shared models count in every policy)
    dead_image_share        the stored link check (`reco ops check-images`): dead / answered image links
                            in a sample of the catalog
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy import stats as sps

from reco import config
from reco.experiments import stats as st
from reco.ops.rollout import percentile

OK, ALARM, NO_DATA = "ok", "alarm", "no data"
STATE_VALUE = {OK: 0, ALARM: 1, NO_DATA: -1}  # what reco_monitor_state exports

# Prometheus metric families exported by the monitors. The alert rules and the dashboard in
# infra/observability may only name metrics from here or from recoapi.metrics (a unit test checks).
METRICS: dict[str, str] = {
    "reco_monitor_value": "Current value of a recommender monitor",
    "reco_monitor_state": "State of a recommender monitor: 0 ok, 1 alarm, -1 no data",
    "reco_monitor_samples": "Impressions (or visitors, or requests) the monitor's value was computed from",
    "reco_monitor_age_seconds": "Seconds since the monitors were last computed",
    "reco_monitor_refresh_ok": "1 if the last attempt to compute the monitors succeeded, else 0",
}
LABELS = ("monitor", "policy", "surface", "experiment")
# Every value the `monitor` label can take. infra/observability/alerts.yml has one rule per name
# (tests/unit/test_ops_observability.py checks both directions).
MONITORS = (
    "latency_p95_ms",
    "fallback_rate",
    "ctr",
    "atc_rate",
    "coverage",
    "popularity_percentile",
    "cold_item_share",
    "min_propensity",
    "ess_ratio",
    "srm_p_value",
    "shadow_error_rate",
    "shadow_drop_rate",
    "canary_rolled_back",
    "drift_features_in_alarm",
    "process_resident_mb",
    "policy_model_mb",
    "dead_image_share",
)


@dataclass(frozen=True)
class MonitorConfig:
    window_hours: float = 24.0
    refresh_seconds: float = 60.0  # the monitors are recomputed at most this often
    max_rows: int = 20_000  # impressions read for the slate statistics, most recent first
    traffic: str = "real"  # real | simulated | all (crawlers and internal requests never count)
    min_impressions: int = 100  # below this a monitor reports "no data"
    max_latency_p95_ms: float = 150.0
    max_fallback_rate: float = 0.20
    max_ctr_drop: float = 0.50  # relative, against the previous window of the same length
    max_atc_drop: float = 0.50
    min_coverage: float = 0.001
    max_popularity_percentile: float = 0.98
    head_exempt: tuple[str, ...] = ("popular", "trending", "category_popular")
    min_cold_item_share: float = 0.0  # alarm when the share is at or below this
    min_propensity: float = 2e-5  # below the smallest floor a shipped exploration setting gives (5e-5)
    min_ess_ratio: float = 0.005  # below what the weakest exploration the loader accepts gives (0.006)
    max_shadow_error_rate: float = 0.05
    max_shadow_drop_rate: float = 0.10
    min_shadow_requests: int = 20
    max_resident_mb: float = 450.0  # the serving process and any one policy's models (PLAN.md 10.5)
    max_dead_image_share: float = 0.02
    min_image_checks: int = 100  # answered links below this: "no data"

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["head_exempt"] = list(self.head_exempt)
        return out


def parse_config(doc: Mapping[str, Any] | None) -> MonitorConfig:
    """Thresholds from the parsed YAML (its `monitors` mapping). Unknown keys raise ValueError."""
    raw = dict((doc or {}).get("monitors") or {})
    known = set(MonitorConfig.__dataclass_fields__)
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"monitors: unknown keys {sorted(unknown)}")
    if "head_exempt" in raw:
        raw["head_exempt"] = tuple(str(p) for p in raw["head_exempt"] or ())
    cfg = MonitorConfig(**raw)
    if cfg.traffic not in ("real", "simulated", "all"):
        raise ValueError("monitors: traffic must be real, simulated or all")
    if cfg.window_hours <= 0 or cfg.refresh_seconds < 0 or cfg.max_rows < 1 or cfg.min_impressions < 1:
        raise ValueError("monitors: window_hours, max_rows and min_impressions must be positive")
    if cfg.max_resident_mb <= 0 or not 0 <= cfg.max_dead_image_share <= 1 or cfg.min_image_checks < 1:
        raise ValueError(
            "monitors: max_resident_mb and min_image_checks must be positive, the dead share in [0, 1]"
        )
    return cfg


def load_config(path: Path | None = None) -> MonitorConfig:
    path = Path(path or config.CONFIGS / "monitors.yaml")
    if not path.is_file():
        return MonitorConfig()
    return parse_config(yaml.safe_load(path.read_text(encoding="utf-8")))


# ------------------------------------------------------------------ formulas


def kish_ess(weights: Iterable[float]) -> float:
    """Kish's effective sample size, (sum w)^2 / sum w^2: the number of equally weighted
    observations that would give the same variance as these weighted ones (Kish, 1965)."""
    w = np.asarray(list(weights), dtype=np.float64)
    if w.size == 0:
        return 0.0
    denom = float((w * w).sum())
    return float(w.sum()) ** 2 / denom if denom > 0 else 0.0


def popularity_percentiles(n_train: np.ndarray) -> np.ndarray:
    """Each item's popularity percentile in [0, 1] from its training-period interaction count:
    0 for the least interacted item, 1 for the most, ties sharing their average rank."""
    n = len(n_train)
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    return (sps.rankdata(np.asarray(n_train), method="average") - 1.0) / (n - 1.0)


# ------------------------------------------------------------------ readings


@dataclass(frozen=True)
class Reading:
    monitor: str
    state: str
    value: float | None = None
    samples: int = 0
    threshold: str = ""
    detail: str = ""
    policy: str = ""
    surface: str = ""
    experiment: str = ""

    def labels(self) -> tuple[str, str, str, str]:
        return (self.monitor, self.policy, self.surface, self.experiment)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _Cell:
    """One policy on one surface."""

    impressions: int = 0  # the whole window, counted in SQL
    clicked: int = 0
    carted: int = 0
    prev_impressions: int = 0
    prev_clicked: int = 0
    prev_carted: int = 0
    scanned: int = 0  # impressions whose slate was read
    min_propensity: float | None = None
    w_sum: float = 0.0  # position-0 weights 1 / propensity
    w_sq: float = 0.0
    w_n: int = 0


@dataclass
class _Policy:
    scanned: int = 0
    fallbacks: int = 0
    latencies: list[float] = field(default_factory=list)
    items: set[int] = field(default_factory=set)
    slots: int = 0
    pop_sum: float = 0.0


class Accumulator:
    """Collects what the monitors need. `pop_pct` and `is_cold` are per-item arrays of the catalog."""

    def __init__(self, pop_pct: np.ndarray, is_cold: np.ndarray) -> None:
        self.pop_pct = pop_pct
        self.is_cold = is_cold
        self.n_items = len(pop_pct)
        self.cells: dict[tuple[str, str], _Cell] = {}
        self.policies: dict[str, _Policy] = {}
        self.slots = 0
        self.cold_slots = 0
        self.scanned = 0

    def cell(self, policy: str, surface: str) -> _Cell:
        return self.cells.setdefault((policy, surface), _Cell())

    def count(self, policy: str, surface: str, impressions: int, previous: bool = False) -> None:
        cell = self.cell(policy, surface)
        if previous:
            cell.prev_impressions += int(impressions)
        else:
            cell.impressions += int(impressions)

    def outcomes(
        self, policy: str, surface: str, event_type: str, requests: int, previous: bool = False
    ) -> None:
        """`requests` impressions of this policy and surface had at least one such outcome."""
        cell = self.cell(policy, surface)
        name = {"click": "clicked", "add_to_cart": "carted"}.get(event_type)
        if name is None:
            return
        attr = f"prev_{name}" if previous else name
        setattr(cell, attr, getattr(cell, attr) + int(requests))

    def impression(
        self,
        policy: str,
        surface: str,
        slate: Sequence[Mapping[str, Any]],
        fallback_used: bool,
        latency_ms: float,
    ) -> None:
        """One logged impression: its slate rows as stored ({item, position, propensity, ...})."""
        self.scanned += 1
        cell = self.cell(policy, surface)
        cell.scanned += 1
        pol = self.policies.setdefault(policy, _Policy())
        pol.scanned += 1
        pol.fallbacks += int(bool(fallback_used))
        pol.latencies.append(float(latency_ms))
        for row in slate or ():
            item = row.get("item")
            if not isinstance(item, int) or not 0 <= item < self.n_items:
                continue
            pol.items.add(item)
            pol.slots += 1
            pol.pop_sum += float(self.pop_pct[item])
            self.slots += 1
            self.cold_slots += int(bool(self.is_cold[item]))
            prop = row.get("propensity")
            if prop is None or not prop > 0:
                continue  # a slot that was not sampled (interleaving, the tail of a listing)
            prop = float(prop)
            if cell.min_propensity is None or prop < cell.min_propensity:
                cell.min_propensity = prop
            if row.get("position") == 0:
                cell.w_sum += 1.0 / prop
                cell.w_sq += 1.0 / (prop * prop)
                cell.w_n += 1


def _rate_drop(
    monitor: str,
    policy: str,
    surface: str,
    hits: int,
    n: int,
    prev_hits: int,
    prev_n: int,
    max_drop: float,
    floor: int,
) -> Reading:
    threshold = f"at most {max_drop:.0%} below the previous window"
    if n < floor:
        return Reading(
            monitor,
            NO_DATA,
            hits / n if n else None,
            n,
            threshold,
            f"{n:,} impressions, fewer than {floor:,}",
            policy,
            surface,
        )
    rate = hits / n
    if prev_n < floor or prev_hits == 0:
        detail = (
            f"{hits:,} of {n:,}; the previous window has too little to compare with ({prev_n:,} impressions)"
        )
        return Reading(monitor, NO_DATA, rate, n, threshold, detail, policy, surface)
    prev = prev_hits / prev_n
    drop = 1.0 - rate / prev
    detail = f"{rate:.2%} now ({hits:,} of {n:,}), {prev:.2%} before ({prev_hits:,} of {prev_n:,})"
    return Reading(monitor, ALARM if drop > max_drop else OK, rate, n, threshold, detail, policy, surface)


def evaluate(acc: Accumulator, cfg: MonitorConfig) -> list[Reading]:
    """The event-log monitors. Experiments, rollouts and drift add their own readings."""
    floor = cfg.min_impressions
    out: list[Reading] = []
    for policy, p in sorted(acc.policies.items()):
        n = p.scanned
        enough = n >= floor
        few = f"{n:,} impressions, fewer than {floor:,}"
        p95 = percentile(p.latencies, 0.95) if p.latencies else None
        limit = f"at most {cfg.max_latency_p95_ms:g} ms"
        state = NO_DATA if not enough else (ALARM if p95 > cfg.max_latency_p95_ms else OK)
        out.append(Reading("latency_p95_ms", state, p95, n, limit, "" if enough else few, policy))
        rate = p.fallbacks / n if n else None
        limit = f"at most {cfg.max_fallback_rate:.0%}"
        state = NO_DATA if not enough else (ALARM if rate > cfg.max_fallback_rate else OK)
        detail = f"{p.fallbacks:,} of {n:,}" if enough else few
        out.append(Reading("fallback_rate", state, rate, n, limit, detail, policy))
        if policy in cfg.head_exempt:
            continue  # a popularity baseline serves the head by design
        coverage = len(p.items) / acc.n_items if acc.n_items else None
        limit = f"at least {cfg.min_coverage:.2%} of the catalog"
        state = NO_DATA if not enough else (ALARM if coverage < cfg.min_coverage else OK)
        detail = f"{len(p.items):,} distinct items in {p.slots:,} slots" if enough else few
        out.append(Reading("coverage", state, coverage, n, limit, detail, policy))
        pop = p.pop_sum / p.slots if p.slots else None
        limit = f"at most {cfg.max_popularity_percentile:.2f}"
        state = (
            NO_DATA if not enough or pop is None else (ALARM if pop > cfg.max_popularity_percentile else OK)
        )
        out.append(Reading("popularity_percentile", state, pop, n, limit, "" if enough else few, policy))
    for (policy, surface), c in sorted(acc.cells.items()):
        if c.impressions or c.prev_impressions:
            args = (c.impressions, c.prev_clicked, c.prev_impressions)
            out.append(_rate_drop("ctr", policy, surface, c.clicked, *args, cfg.max_ctr_drop, floor))
            args = (c.impressions, c.prev_carted, c.prev_impressions)
            out.append(_rate_drop("atc_rate", policy, surface, c.carted, *args, cfg.max_atc_drop, floor))
        if not c.scanned:
            continue
        enough = c.w_n >= floor
        few = f"{c.w_n:,} sampled impressions, fewer than {floor:,}"
        limit = f"at least {cfg.min_propensity:g}"
        state = (
            NO_DATA
            if not enough or c.min_propensity is None
            else (ALARM if c.min_propensity < cfg.min_propensity else OK)
        )
        out.append(
            Reading(
                "min_propensity",
                state,
                c.min_propensity,
                c.w_n,
                limit,
                "" if enough else few,
                policy,
                surface,
            )
        )
        ratio = (c.w_sum * c.w_sum / c.w_sq) / c.w_n if c.w_n and c.w_sq > 0 else None
        limit = f"at least {cfg.min_ess_ratio:.0%} of the impressions"
        state = NO_DATA if not enough or ratio is None else (ALARM if ratio < cfg.min_ess_ratio else OK)
        detail = (
            f"effective sample size {ratio * c.w_n:,.0f} of {c.w_n:,}"
            if enough and ratio is not None
            else few
        )
        out.append(Reading("ess_ratio", state, ratio, c.w_n, limit, detail, policy, surface))
    # the whole store: are cold items still shown at all?
    n = acc.scanned
    share = acc.cold_slots / acc.slots if acc.slots else None
    limit = f"above {cfg.min_cold_item_share:.2%} of the served slots"
    if n < floor or share is None:
        out.append(
            Reading("cold_item_share", NO_DATA, share, n, limit, f"{n:,} impressions, fewer than {floor:,}")
        )
    else:
        state = ALARM if share <= cfg.min_cold_item_share else OK
        out.append(
            Reading("cold_item_share", state, share, n, limit, f"{acc.cold_slots:,} of {acc.slots:,} slots")
        )
    return out


def srm_reading(
    experiment_id: str, counts: Sequence[int], shares: Sequence[float], threshold: float = st.SRM_THRESHOLD
) -> Reading:
    """The sample-ratio check of one running experiment, as a monitor."""
    result = st.srm_check(counts, shares, threshold)
    n = int(sum(counts))
    limit = f"p at least {result.threshold:g}"
    if not result.checked:
        return Reading("srm_p_value", NO_DATA, None, n, limit, result.note, experiment=experiment_id)
    detail = f"observed {result.observed}, expected {[round(e, 1) for e in result.expected]}"
    state = ALARM if result.mismatch else OK
    return Reading("srm_p_value", state, result.p_value, n, limit, detail, experiment=experiment_id)


def shadow_readings(
    shadows: Mapping[str, Mapping[str, Any]], counters: Mapping[str, int] | None, cfg: MonitorConfig
) -> list[Reading]:
    """`shadows`: surface -> {n, error_rate, ...} from the table events_shadow; `counters`: the
    shadow worker's own counts for this process, or None when no worker has started."""
    out = []
    for surface, s in sorted(shadows.items()):
        n = int(s.get("n", 0))
        rate = s.get("error_rate")
        limit = f"at most {cfg.max_shadow_error_rate:.0%}"
        if n < cfg.min_shadow_requests or rate is None:
            detail = f"{n:,} shadow requests, fewer than {cfg.min_shadow_requests:,}"
            out.append(Reading("shadow_error_rate", NO_DATA, rate, n, limit, detail, surface=surface))
            continue
        state = ALARM if rate > cfg.max_shadow_error_rate else OK
        detail = f"challenger {s.get('challenger', '')}"
        out.append(Reading("shadow_error_rate", state, float(rate), n, limit, detail, surface=surface))
    if counters is not None:
        offered = int(counters.get("offered", 0))
        dropped = int(counters.get("dropped", 0))
        limit = f"at most {cfg.max_shadow_drop_rate:.0%}"
        if offered < cfg.min_shadow_requests:
            detail = f"{offered:,} offered by this process, fewer than {cfg.min_shadow_requests:,}"
            out.append(
                Reading(
                    "shadow_drop_rate",
                    NO_DATA,
                    dropped / offered if offered else None,
                    offered,
                    limit,
                    detail,
                )
            )
        else:
            rate = dropped / offered
            state = ALARM if rate > cfg.max_shadow_drop_rate else OK
            out.append(
                Reading(
                    "shadow_drop_rate", state, rate, offered, limit, f"{dropped:,} of {offered:,} dropped"
                )
            )
    return out


def canary_readings(rollouts: Iterable[Mapping[str, Any]]) -> list[Reading]:
    """`rollouts`: the status list of recoapi.services.rollout. One reading per canary."""
    out = []
    for r in rollouts:
        if r.get("mode") != "canary":
            continue
        window = r.get("window") or {}
        tripped = window.get("tripped")
        requests = int(window.get("requests", 0))
        detail = (
            tripped or f"challenger {r.get('challenger', '')}, {requests:,} requests seen by this process"
        )
        state = ALARM if tripped else OK
        out.append(
            Reading(
                "canary_rolled_back",
                state,
                1.0 if tripped else 0.0,
                requests,
                "not rolled back",
                detail,
                surface=str(r.get("surface", "")),
            )
        )
    return out


def drift_reading(doc: Mapping[str, Any] | None) -> Reading:
    """From the stored drift report (the Lab document `drift`), if there is one."""
    monitor = ((doc or {}).get("data") or {}).get("monitor") if isinstance(doc, Mapping) else None
    limit = "no feature in alarm"
    if not isinstance(monitor, Mapping) or "features_in_alarm" not in monitor:
        return Reading(
            "drift_features_in_alarm", NO_DATA, None, 0, limit, "no drift report has been generated"
        )
    n = int(monitor["features_in_alarm"])
    total = int(monitor.get("features", 0))
    detail = f"{', '.join(monitor.get('in_alarm') or []) or 'none'}; report of {(doc or {}).get('generated_at', '?')}"
    return Reading("drift_features_in_alarm", ALARM if n > 0 else OK, float(n), total, limit, detail)


def memory_readings(
    process_mb: float | None,
    policies: Mapping[str, Mapping[str, Any]],
    cfg: MonitorConfig,
) -> list[Reading]:
    """`policies` maps a policy id to {"mb": bytes of its loaded models / 1e6, "loaded": how many of
    its models are in memory, "models": how many it names}. A policy with no model in memory is not
    listed: it holds nothing yet."""
    limit = f"at most {cfg.max_resident_mb:g} MB"
    if process_mb is None:
        out = [Reading("process_resident_mb", NO_DATA, None, 0, limit, "not readable on this platform")]
    else:
        state = ALARM if process_mb > cfg.max_resident_mb else OK
        out = [Reading("process_resident_mb", state, float(process_mb), 1, limit, "this API process")]
    for policy, row in sorted(policies.items()):
        loaded, total = int(row.get("loaded", 0)), int(row.get("models", 0))
        if loaded == 0:
            continue
        mb = float(row["mb"])
        detail = f"{loaded} of {total} models in memory" + (
            "" if loaded == total else "; the rest load on first use"
        )
        state = ALARM if mb > cfg.max_resident_mb else OK
        out.append(Reading("policy_model_mb", state, mb, loaded, limit, detail, policy))
    return out


def image_reading(report: Mapping[str, Any] | None, cfg: MonitorConfig) -> Reading:
    """From the stored link check (`reco ops check-images`), if there is one."""
    limit = f"at most {cfg.max_dead_image_share:.0%} of the links that answered"
    if not isinstance(report, Mapping) or "sampled" not in report:
        return Reading(
            "dead_image_share", NO_DATA, None, 0, limit, "no link check has been run (reco ops check-images)"
        )
    sampled, answered, dead = (int(report.get(k) or 0) for k in ("sampled", "answered", "dead"))
    when = report.get("generated_at", "?")
    if sampled == 0 or answered * 2 < sampled:
        detail = f"{answered:,} of {sampled:,} sampled links got an answer: the check could not reach the image host ({when})"
        return Reading("dead_image_share", NO_DATA, None, answered, limit, detail)
    share = dead / answered
    detail = f"{dead:,} dead of {answered:,} answered ({sampled:,} sampled), checked {when}"
    if answered < cfg.min_image_checks:
        return Reading(
            "dead_image_share",
            NO_DATA,
            share,
            answered,
            limit,
            f"{detail}; fewer than {cfg.min_image_checks:,}",
        )
    return Reading(
        "dead_image_share", ALARM if share > cfg.max_dead_image_share else OK, share, answered, limit, detail
    )


def summarise(readings: Iterable[Reading]) -> dict[str, int]:
    counts = {OK: 0, ALARM: 0, NO_DATA: 0}
    for r in readings:
        counts[r.state] = counts.get(r.state, 0) + 1
    return counts
