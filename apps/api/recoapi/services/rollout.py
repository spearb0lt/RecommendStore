"""Champion and challenger in the request path: canary, automatic rollback, shadow.

`plan` is called by `recs.serve` for a request nobody else has decided (no explicit policy, no
running experiment, no bandit). On a surface with a rollout it returns what happens to the request:

    canary   the visitor's sticky side, `challenger` or `champion`. A challenger request is scored
             by `recommend`, which watches it: an exception is caught and the champion serves
             instead; errors and engine time go into a rolling window per surface (`HealthWindow`),
             and when the window trips the canary is off for this process until `reset` or a restart.
    shadow   the champion serves as usual; afterwards `shadow` hands a copy of the request to a
             background worker, which scores it with the challenger and writes the slate to
             `events_shadow`. The shopper never sees it.

Why a queue and one worker thread, not FastAPI's BackgroundTasks. Both run after the live slate is
built. A background task runs once per request with no bound: under load every request adds one
and the shadow work grows with traffic. The queue is bounded, so a burst costs at most
`queue_size` waiting requests; when it is full the shadow request is dropped and counted, and the
request that offered it is not delayed by a single lock wait (`put_nowait`). One worker caps the
CPU a shadow can take from live traffic at one thread's worth, and the worker writes in its own
session, so a failed shadow can never poison a request's transaction. It also needs no change at
the call sites of `serve`. The cost: shadow work is lost when the process stops, which is
acceptable for a log that only informs a promotion decision.

The challenger's slate goes through the same exploration layer as any other: `Engine.recommend`
samples it, and the row stores the propensity of every position with the exploration settings.
"""

from __future__ import annotations

import dataclasses
import logging
import queue
import random
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from reco.ops.rollout import HealthWindow, Rollout, RolloutBook, in_canary, load_rollouts, percentile
from reco.serving.engine import RecContext, Slate
from reco.serving.policy import SURFACES
from recoapi import metrics
from recoapi.deps import Visitor
from recoapi.models import ShadowEvent
from recoapi.services import llm
from recoapi.state import AppState

log = logging.getLogger("recoapi.rollout")

BOOK = "rollout"  # key in AppState.extras; tests put their own book there
HEALTH = "rollout_health"  # surface -> HealthWindow
WORKER = "rollout_shadow"  # the ShadowWorker
_GUARD = threading.Lock()  # protects the creation of windows and of the worker

CANARY_OFF, CANARY_RUNNING, CANARY_ROLLED_BACK = 0, 1, 2


# ------------------------------------------------------------------ definitions


def champions(state: AppState) -> dict[str, str]:
    """The champion alias: every surface's default policy."""
    return {surface: state.engine.book.default_for(surface) for surface in SURFACES}


def _definitions_path(state: AppState) -> Path | None:
    """RECO_ROLLOUT_FILE, when set: a run that needs its own rollout plan (a recorded canary, say)
    uses a file of its own and leaves configs/rollout.yaml as shipped. A path that is not a file
    is an error in the setting, so it is logged and the shipped file is used."""
    raw = getattr(state.settings, "reco_rollout_file", "").strip()
    if not raw:
        return None
    path = Path(raw)
    if not path.is_file():
        log.warning("RECO_ROLLOUT_FILE does not name a file; using configs/rollout.yaml")
        return None
    return path


def book(state: AppState) -> RolloutBook:
    """The rollout definitions, loaded once per process from configs/rollout.yaml. A broken
    definition is dropped and logged; it never takes a recommendation request down."""
    found = state.extras.get(BOOK)
    if found is None:
        try:
            found = load_rollouts(
                path=_definitions_path(state),
                policies=set(state.engine.book.policies),
                defaults=champions(state),
                strict=False,
            )
        except Exception as exc:  # unreadable file: run without rollouts
            log.warning("rollouts are off: could not read the definitions (%s)", type(exc).__name__)
            found = RolloutBook()
        policies = state.engine.book
        for surface, rollout in list(found.rollouts.items()):
            why = policies.not_routable([rollout.challenger], [surface])
            if why is not None:  # the deployment profile withholds a model the challenger needs
                del found.rollouts[surface]
                found.problems.append(f"{surface}: {why}")
        for problem in found.problems:
            log.warning("rollout definition dropped: %s", problem)
        state.extras[BOOK] = found
    return found


def health(state: AppState, rollout: Rollout) -> HealthWindow:
    """The rollback window of a surface's canary, created on first use."""
    with _GUARD:
        windows: dict[str, HealthWindow] = state.extras.setdefault(HEALTH, {})
        window = windows.get(rollout.surface)
        if window is None or window.thresholds != rollout.rollback:
            window = windows[rollout.surface] = HealthWindow(rollout.rollback)
            metrics.CANARY_STATE.labels(rollout.surface).set(CANARY_RUNNING)
        return window


def reset(state: AppState, surface: str | None = None) -> list[str]:
    """Clear tripped canaries (one surface, or all) so they run again. Returns the surfaces reset.
    This is the explicit reset; the other way back is a restart."""
    done = []
    for name, window in dict(state.extras.get(HEALTH) or {}).items():
        if (surface is None or name == surface) and window.tripped is not None:
            window.reset()
            metrics.CANARY_STATE.labels(name).set(CANARY_RUNNING)
            log.warning("canary on %s was reset and runs again", name)
            done.append(name)
    return done


def forget_health(state: AppState, surfaces: list[str]) -> None:
    """Drop the rollback windows of these surfaces: their challenger changed, so what the window
    counted describes a policy that is no longer the challenger."""
    with _GUARD:
        windows: dict[str, HealthWindow] = state.extras.get(HEALTH) or {}
        for surface in surfaces:
            if windows.pop(surface, None) is not None:
                metrics.CANARY_STATE.labels(surface).set(CANARY_OFF)


# ------------------------------------------------------------------ the request path


@dataclass
class Plan:
    """What a rollout does with one request."""

    rollout: Rollout
    arm: str  # challenger | champion (the two sides of a canary) | shadow
    outcome: str = "served"  # a challenger request: served | degraded | failed

    @property
    def policy_id(self) -> str | None:
        """The policy to ask the engine for; None is the surface default."""
        return self.rollout.challenger if self.arm == "challenger" else None

    def to_log(self) -> dict[str, Any] | None:
        """The tag for the impression's context, so the two sides of a canary can be compared.
        A shadow leaves the live impression untagged: its record is the row in `events_shadow`."""
        if self.arm == "shadow":
            return None
        return {
            "surface": self.rollout.surface,
            "mode": self.rollout.mode,
            "arm": self.arm,
            "challenger": self.rollout.challenger,
            "share": self.rollout.share,
            "outcome": self.outcome,
        }


def plan(state: AppState, me: Visitor, surface: str) -> Plan | None:
    """The rollout's decision for this request, or None when no rollout touches it. Crawlers and
    internal requests take no part, and neither does anyone once a canary has rolled back."""
    rollout = book(state).on(surface)
    if rollout is None or me.is_bot or me.is_internal:
        return None
    if rollout.shadow:
        return Plan(rollout, "shadow")
    if health(state, rollout).tripped is not None:
        return None
    return Plan(rollout, "challenger" if in_canary(rollout, me.id) else "champion")


def _record(state: AppState, rollout: Rollout, error: bool, latency_ms: float) -> None:
    reason = health(state, rollout).record(error, latency_ms)
    if reason is not None:
        metrics.CANARY_STATE.labels(rollout.surface).set(CANARY_ROLLED_BACK)
        metrics.CANARY_ROLLBACKS.labels(rollout.surface).inc()
        log.warning(
            "canary rolled back on %s: challenger %s, %s. It stays off until a restart or an explicit reset.",
            rollout.surface,
            rollout.challenger,
            reason,
        )


def recommend(state: AppState, ctx: RecContext, plan: Plan | None) -> Slate:
    """Score the request. A canary's challenger request is watched: if the engine raises, the
    champion serves the shopper instead and the failure is counted against the canary."""
    engine = state.engine
    if plan is None or plan.arm != "challenger":
        slate = engine.recommend(ctx)
        if plan is not None and plan.arm == "champion":
            metrics.CANARY_REQUESTS.labels(ctx.surface, "champion", "served").inc()
        return slate
    rollout = plan.rollout
    t0 = time.perf_counter()
    try:
        slate = engine.recommend(ctx)
    except Exception as exc:
        log.warning(
            "canary challenger %s failed on %s: %s", rollout.challenger, ctx.surface, type(exc).__name__
        )
        plan.outcome = "failed"
        metrics.CANARY_REQUESTS.labels(ctx.surface, "challenger", "failed").inc()
        _record(state, rollout, True, (time.perf_counter() - t0) * 1000.0)
        return engine.recommend(dataclasses.replace(ctx, policy_id=None))
    # a slate the fallback had to fill, or one served by another policy because the challenger's
    # artifacts are missing, is not the challenger working
    degraded = slate.policy.id != rollout.challenger or (bool(slate.items) and slate.fallback_used)
    plan.outcome = "degraded" if degraded else "served"
    metrics.CANARY_REQUESTS.labels(ctx.surface, "challenger", plan.outcome).inc()
    _record(state, rollout, degraded, slate.latency_ms)
    return slate


# ------------------------------------------------------------------ shadow


@dataclass(frozen=True)
class ShadowJob:
    rollout: Rollout
    ctx: RecContext  # the live request's context, pointed at the challenger
    live_request_id: str
    champion_policy: str
    shown: tuple[int, ...]
    is_simulated: bool


class ShadowWorker:
    """A bounded queue and one daemon thread. `offer` never blocks: a full queue drops the job."""

    def __init__(self, state: AppState, size: int) -> None:
        self._state = state
        self._queue: queue.Queue[ShadowJob | None] = queue.Queue(maxsize=size)
        self._thread = threading.Thread(target=self._run, name="reco-shadow", daemon=True)
        self.offered = 0
        self.dropped = 0
        self.done = 0
        self.failed = 0
        self._thread.start()

    def offer(self, job: ShadowJob) -> bool:
        self.offered += 1
        try:
            self._queue.put_nowait(job)
        except queue.Full:
            self.dropped += 1
            metrics.SHADOW_REQUESTS.labels(job.rollout.surface, "dropped").inc()
            return False
        metrics.SHADOW_QUEUE.set(self._queue.qsize())
        return True

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                score_shadow(self._state, job)
                self.done += 1
            except Exception as exc:  # the worker must survive anything a job does
                self.failed += 1
                log.warning("shadow request lost: %s", type(exc).__name__)
            finally:
                self._queue.task_done()
                metrics.SHADOW_QUEUE.set(self._queue.qsize())

    def drain(self, timeout: float = 10.0) -> bool:
        """Wait until every offered job has been handled. For tests and for a clean shutdown."""
        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.005)
        return not self._queue.unfinished_tasks

    def stop(self, timeout: float = 5.0) -> None:
        self.drain(timeout)
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            return
        self._thread.join(timeout)

    def snapshot(self) -> dict[str, int]:
        return {
            "offered": self.offered,
            "dropped": self.dropped,
            "done": self.done,
            "failed": self.failed,
            "waiting": self._queue.qsize(),
            "queue_size": self._queue.maxsize,
        }


def worker(state: AppState, create: bool = True) -> ShadowWorker | None:
    with _GUARD:
        found = state.extras.get(WORKER)
        if found is None and create:
            found = state.extras[WORKER] = ShadowWorker(state, book(state).queue_size)
        return found


def drain(state: AppState, timeout: float = 10.0) -> bool:
    found = worker(state, create=False)
    return True if found is None else found.drain(timeout)


def shutdown(state: AppState) -> None:
    found = state.extras.pop(WORKER, None)
    if found is not None:
        found.stop()


def shadow(state: AppState, me: Visitor, ctx: RecContext, slate: Slate, plan: Plan | None) -> bool:
    """Hand a copy of a served request to the shadow worker. Returns whether it was queued. Called
    after the live slate is built and logged; it does no scoring and waits for nothing."""
    if plan is None or plan.arm != "shadow" or not slate.items:
        return False
    rollout = plan.rollout
    if rollout.sample < 1.0 and random.random() >= rollout.sample:
        return False
    job = ShadowJob(
        rollout=rollout,
        # the same shopper context; a fresh random draw, no Lab trace, no position swap
        ctx=dataclasses.replace(
            ctx,
            policy_id=rollout.challenger,
            exclude=set(ctx.exclude),
            seed=None,
            trace=False,
            position_swap=None,
        ),
        live_request_id=slate.request_id,
        champion_policy=slate.policy.id,
        shown=tuple(slate.items),
        is_simulated=bool(me.user.is_simulated),
    )
    found = worker(state)
    return found is not None and found.offer(job)


def overlap_at_k(shown: tuple[int, ...] | list[int], other: list[int]) -> float | None:
    """Share of the shown slate's items that the other slate also holds; k is the shown length."""
    if not shown:
        return None
    return len(set(shown) & set(other[: len(shown)])) / len(shown)


def score_shadow(state: AppState, job: ShadowJob) -> None:
    """Score one shadow request with the challenger and log it. Runs on the worker thread, in a
    session of its own. The LLM re-ranker is forced off: a shadow never spends a model call."""
    rollout = job.rollout
    t0 = time.perf_counter()
    slate: Slate | None = None
    error: str | None = None
    try:
        with llm.scope("off"):
            slate = state.engine.recommend(job.ctx)
    except Exception as exc:
        error = type(exc).__name__[:80]
    elapsed_ms = slate.latency_ms if slate is not None else (time.perf_counter() - t0) * 1000.0
    items = slate.items if slate is not None else []
    rows = (
        [
            {"item": item, "position": pos, "score": score, "propensity": prop}
            for pos, (item, score, prop) in enumerate(
                zip(slate.items, slate.scores, slate.propensities, strict=True)
            )
        ]
        if slate is not None
        else []
    )
    row = ShadowEvent(
        live_request_id=job.live_request_id,
        surface=rollout.surface,
        champion_policy=job.champion_policy,
        challenger_policy=rollout.challenger,
        served_by=slate.policy.id if slate is not None else "",
        slate=rows,
        exploration=slate.explore.to_json() if slate is not None else {},
        rng_seed=slate.rng_seed if slate is not None else 0,
        k=len(job.shown),
        overlap_at_k=overlap_at_k(job.shown, items) if slate is not None else None,
        latency_ms=round(elapsed_ms, 3),
        fallback_used=bool(slate.fallback_used) if slate is not None else False,
        error=error,
        is_simulated=job.is_simulated,
    )
    with state.db() as db:
        db.add(row)
        db.commit()
    outcome = "error" if error else "scored"
    metrics.SHADOW_REQUESTS.labels(rollout.surface, outcome).inc()
    if slate is not None:
        metrics.SHADOW_LATENCY.labels(rollout.surface, slate.policy.id).observe(elapsed_ms / 1000.0)


# ------------------------------------------------------------------ reading it back


def shadow_health(db: Session, since: datetime, limit: int = 20_000) -> dict[str, dict[str, Any]]:
    """Per surface, over the shadow rows since `since`: how many, how many failed or needed the
    fallback, the mean overlap with the shown slate, the p95 engine time."""
    rows = db.execute(
        select(
            ShadowEvent.surface,
            ShadowEvent.challenger_policy,
            ShadowEvent.served_by,
            ShadowEvent.error,
            ShadowEvent.fallback_used,
            ShadowEvent.overlap_at_k,
            ShadowEvent.latency_ms,
            ShadowEvent.is_simulated,
        )
        .where(ShadowEvent.ts >= since)
        .order_by(ShadowEvent.ts.desc())
        .limit(limit)
    )
    grouped: dict[str, dict[str, Any]] = {}
    for surface, challenger, served_by, error, fallback, overlap, latency, simulated in rows:
        g = grouped.setdefault(
            surface,
            {
                "challenger": challenger,
                "n": 0,
                "errors": 0,
                "fallbacks": 0,
                "simulated": 0,
                "overlaps": [],
                "ms": [],
            },
        )
        g["n"] += 1
        g["simulated"] += int(bool(simulated))
        failed = error is not None or (served_by or challenger) != challenger
        g["errors"] += int(failed)
        g["fallbacks"] += int(bool(fallback))
        if overlap is not None and not failed:
            g["overlaps"].append(float(overlap))
        if error is None:
            g["ms"].append(float(latency))
    out: dict[str, dict[str, Any]] = {}
    for surface, g in grouped.items():
        out[surface] = {
            "challenger": g["challenger"],
            "n": g["n"],
            "simulated": g["simulated"],
            "error_rate": g["errors"] / g["n"],
            "fallback_rate": g["fallbacks"] / g["n"],
            "mean_overlap": sum(g["overlaps"]) / len(g["overlaps"]) if g["overlaps"] else None,
            "p95_ms": percentile(g["ms"], 0.95) if g["ms"] else None,
        }
    return out


def status(state: AppState) -> list[dict[str, Any]]:
    """Every defined rollout with its effective state in this process."""
    champion = champions(state)
    windows: dict[str, HealthWindow] = state.extras.get(HEALTH) or {}
    out = []
    for rollout in book(state).rollouts.values():
        window = windows.get(rollout.surface)
        snap = window.snapshot() if window is not None else None
        if rollout.canary:
            effective = "rolled back" if snap and snap["tripped"] else "canary running"
        else:
            effective = rollout.mode
        out.append(
            {
                **rollout.to_json(),
                "champion": champion.get(rollout.surface, ""),
                "state": effective,
                "window": snap if rollout.canary else None,
            }
        )
    return out


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def _ms(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1f} ms"


def lab_section(db: Session, state: AppState, since: datetime) -> dict[str, Any]:
    """A Lab section (docs/lab-documents.md): the rollouts of this deployment and their health."""
    rollouts = status(state)
    shadows = shadow_health(db, since) if any(r["mode"] == "shadow" for r in rollouts) else {}
    found = worker(state, create=False)
    counters = found.snapshot() if found is not None else None
    rows = []
    for r in rollouts:
        detail = "nothing runs"
        if r["mode"] == "shadow":
            s = shadows.get(r["surface"])
            detail = (
                "no shadow slate logged in the window"
                if s is None
                else f"{s['n']:,} shadow slates, errors {_pct(s['error_rate'])}, fallback {_pct(s['fallback_rate'])}, "
                f"overlap with the shown slate {_pct(s['mean_overlap'])}, p95 {_ms(s['p95_ms'])}"
                + (f" ({s['simulated']:,} from simulated visitors)" if s["simulated"] else "")
            )
        elif r["mode"] == "canary":
            w = r["window"]
            t = r["rollback"]
            if w is None:
                detail = f"{r['share']:.0%} of visitors; no challenger request seen by this process yet"
            else:
                detail = (
                    f"{r['share']:.0%} of visitors; {w['requests']:,} challenger requests, last {w['in_window']}: "
                    f"errors {_pct(w['error_rate'])} (limit {t['max_error_rate']:.0%}), "
                    f"p95 {_ms(w['p95_ms'])} (limit {t['max_p95_ms']:g} ms)"
                )
                if w["tripped"]:
                    detail += f". Rolled back: {w['tripped']}"
        rows.append(
            {
                "surface": r["surface"],
                "champion": r["champion"],
                "challenger": r["challenger"],
                "state": r["state"],
                "detail": detail,
            }
        )
    blocks: list[dict[str, Any]] = []
    if any(r["state"] == "rolled back" for r in rollouts):
        blocks.append(
            {
                "type": "note",
                "tone": "danger",
                "text": "A canary has rolled back in this process. It stays off until the API restarts or the window "
                "is reset; the challenger is not retried on its own.",
            }
        )
    blocks.append(
        {
            "type": "table",
            "title": "Rollouts defined in configs/rollout.yaml",
            "columns": [
                {"key": "surface", "label": "Surface", "format": "text", "align": "left"},
                {"key": "champion", "label": "Champion (surface default)", "format": "text", "align": "left"},
                {"key": "challenger", "label": "Challenger", "format": "text", "align": "left"},
                {"key": "state", "label": "State", "format": "text", "align": "left"},
                {"key": "detail", "label": "Health", "format": "text", "align": "left"},
            ],
            "rows": rows,
            "caption": "Canary numbers are counted by this serving process since it started. Shadow numbers are read "
            "from the table events_shadow over the monitoring window.",
        }
    )
    if counters is not None:
        blocks.append(
            {
                "type": "kv",
                "title": "Shadow worker (this process)",
                "rows": [
                    ["Requests offered", f"{counters['offered']:,}"],
                    ["Scored and logged", f"{counters['done']:,}"],
                    ["Dropped because the queue was full", f"{counters['dropped']:,}"],
                    ["Lost to an error", f"{counters['failed']:,}"],
                    ["Waiting now", f"{counters['waiting']:,} of {counters['queue_size']:,}"],
                ],
            }
        )
    return {
        "id": "rollout",
        "title": "Champion, challenger, shadow and canary",
        "text": "The champion of a surface is its default policy; the challenger is named in configs/rollout.yaml. "
        "A shadow challenger scores a copy of each request and is never shown. A canary serves the challenger to "
        "a fixed share of visitors and turns itself off when its error rate or latency crosses its thresholds. "
        "An explicit policy, a running experiment and a bandit all take precedence over a canary.",
        "blocks": blocks
        if rollouts
        else [{"type": "note", "tone": "info", "text": "No rollout is defined on this deployment."}],
    }


__all__ = [
    "Plan",
    "book",
    "drain",
    "health",
    "lab_section",
    "plan",
    "recommend",
    "reset",
    "shadow",
    "shadow_health",
    "shutdown",
    "status",
]
