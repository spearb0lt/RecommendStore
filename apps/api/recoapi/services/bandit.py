"""The live policy-selection bandit: which policy serves a request, and learning from what followed.

`choose` is called in the request path for a surface that a running selector owns. It draws an arm
from a probability vector that is a pure function of the stored state, and the caller logs the arm
and its probability with the impression. Nothing is learned in the request that made the choice:
outcomes arrive later, so `settle` joins impressions older than the attribution window to their
outcomes, applies the rewards and stores the new state. A serving process settles and re-reads the
state at most every `refresh_seconds`, in a transaction of its own.

State lives in the `bandit_state` table, one row per arm. Each row also carries the cursor (the
time up to which impressions have been settled) and how many of the arm's observations came from
simulated visitors, so the Lab can say what the state was learned from.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from reco.bandits import live
from reco.bandits.config import Selector, SelectorBook, load_selectors
from recoapi.deps import Visitor
from recoapi.models import BanditState, Impression, Outcome
from recoapi.state import AppState

log = logging.getLogger("recoapi.bandit")

BOOK = "bandits"  # key in AppState.extras; tests put their own book there
CACHE = "bandit_cache"
LOCKS = "bandit_locks"
CHUNK = 500  # request ids per outcome query
# An impression gets its timestamp when it is written and is committed a moment later. A run whose
# cutoff is the present could read just before such a row is committed and move the cursor past it
# for good. So no cutoff comes closer to `now` than this, whatever the attribution window is.
IN_FLIGHT = timedelta(seconds=2)
_GUARD = threading.Lock()  # protects the creation of per-selector locks


# ------------------------------------------------------------------ definitions


def book(state: AppState) -> SelectorBook:
    """The selector definitions, loaded once per process from configs/bandits.yaml. A broken
    definition is dropped and logged; it never takes a recommendation request down."""
    found = state.extras.get(BOOK)
    if found is None:
        try:
            found = load_selectors(policies=set(state.engine.book.policies), strict=False)
        except Exception as exc:  # unreadable file: run without bandits
            log.warning("bandits are off: could not read the definitions (%s)", type(exc).__name__)
            found = SelectorBook()
        policies = state.engine.book
        for sel in list(found.selectors.values()):
            why = policies.not_routable(sel.arms, [sel.surface])
            if why is not None:  # the deployment profile withholds a model an arm needs
                del found.selectors[sel.id]
                found.problems.append(f"{sel.id}: {why}")
        for problem in found.problems:
            log.warning("bandit definition dropped: %s", problem)
        state.extras[BOOK] = found
    return found


# ------------------------------------------------------------------ stored state


def _cursor_of(rows: list[BanditState]) -> datetime | None:
    stamps = []
    for row in rows:
        raw = (row.params or {}).get("cursor")
        if raw:
            try:
                stamps.append(datetime.fromisoformat(raw))
            except ValueError:
                continue
    return max(stamps) if stamps else None


def _state_of(sel: Selector, rows: list[BanditState]) -> dict[str, Any]:
    stored = [{"arm": r.arm, "params": r.params or {}, "pulls": r.pulls} for r in rows]
    bandit_state = live.from_rows(stored, sel.arms, algorithm=sel.algorithm)
    bandit_state["algorithm"] = sel.algorithm  # the definition decides, not what an old row says
    return bandit_state


def _simulated_of(sel: Selector, rows: list[BanditState]) -> dict[str, int]:
    seen = {r.arm: int((r.params or {}).get("sim", 0)) for r in rows}
    return {arm: seen.get(arm, 0) for arm in sel.arms}


def load(db: Session, sel: Selector) -> dict[str, Any]:
    """The selector's state as stored. Arms without a row start from the prior."""
    rows = list(db.execute(select(BanditState).where(BanditState.policy_id == sel.id)).scalars())
    return _state_of(sel, rows)


def settle(state: AppState, sel: Selector, now: datetime | None = None) -> dict[str, Any]:
    """Count the impressions whose attribution window has closed, and return the new state.

    Impressions of the selector's surface with `cursor <= ts < cutoff` that carry this selector's
    tag are joined to their outcomes by request id; each is one observation for the arm that served
    it. The cutoff is `now - window_minutes` and becomes the next cursor, so consecutive runs cover
    half-open intervals that neither overlap nor leave a gap: an impression stamped exactly at a
    cutoff belongs to the next run, never to both and never to neither. Runs in its own transaction
    and locks the selector's rows, so two processes cannot count an impression twice.
    """
    now = now or datetime.now(UTC)
    cutoff = now - max(timedelta(minutes=sel.window_minutes), IN_FLIGHT)
    with state.db() as db:
        rows = list(
            db.execute(select(BanditState).where(BanditState.policy_id == sel.id).with_for_update()).scalars()
        )
        bandit_state = _state_of(sel, rows)
        simulated = _simulated_of(sel, rows)
        cursor = _cursor_of(rows)
        if cursor is not None and cursor >= cutoff and len(rows) >= len(sel.arms):
            return bandit_state  # nothing new can have closed
        query = (
            select(Impression.request_id, Impression.context_snapshot, Impression.is_simulated)
            .where(Impression.surface == sel.surface, Impression.ts < cutoff)
            .order_by(Impression.ts, Impression.request_id)
        )
        if cursor is not None:
            query = query.where(Impression.ts >= cursor)
        served: list[tuple[str, str, float, bool]] = []
        for request_id, snapshot, is_simulated in db.execute(query):
            tag = (snapshot or {}).get("bandit") or {}
            arm = tag.get("arm")
            if tag.get("id") != sel.id or arm not in bandit_state["arms"]:
                continue
            served.append((request_id, arm, float(tag.get("propensity") or 0.0), bool(is_simulated)))
        seen: dict[str, set[str]] = {}
        for start in range(0, len(served), CHUNK):
            ids = [s[0] for s in served[start : start + CHUNK]]
            outcomes = db.execute(
                select(Outcome.request_id, Outcome.event_type).where(
                    Outcome.request_id.in_(ids), Outcome.is_bot.is_(False)
                )
            )
            for request_id, event_type in outcomes:
                seen.setdefault(request_id, set()).add(event_type)
        usable = [s for s in served if s[2] > 0.0]
        if usable:
            bandit_state = live.update_many(
                bandit_state,
                [s[1] for s in usable],
                [live.reward_from_outcomes(seen.get(s[0], ()), sel.reward) for s in usable],
                [s[2] for s in usable],
                sel.discount,
            )
            for _, arm, _, is_simulated in usable:
                simulated[arm] += int(is_simulated)
        stamp = max(cutoff, cursor) if cursor is not None else cutoff
        stored = {r.arm: r for r in rows}
        for row in live.to_rows(bandit_state, sel.id):
            params = {
                **row["params"],
                "cursor": stamp.isoformat(),
                "sim": simulated[row["arm"]],
                "reward": sel.reward,
            }
            existing = stored.get(row["arm"])
            if existing is None:
                db.add(BanditState(policy_id=sel.id, arm=row["arm"], params=params, pulls=row["pulls"]))
            else:
                existing.params, existing.pulls = params, row["pulls"]
        db.commit()
        return bandit_state


# ------------------------------------------------------------------ the request path


@dataclass(frozen=True)
class Draw:
    selector: Selector
    arm: str
    propensity: float
    probabilities: dict[str, float]
    updates: int  # observations the state had seen when the arm was drawn

    def to_log(self) -> dict[str, Any]:
        """What goes into the impression: enough to reward the arm and to re-weight the decision."""
        return {
            "id": self.selector.id,
            "arm": self.arm,
            "propensity": self.propensity,
            "probabilities": self.probabilities,
            "algorithm": self.selector.algorithm,
            "updates": self.updates,
        }


def _lock(state: AppState, selector_id: str) -> threading.Lock:
    with _GUARD:
        return state.extras.setdefault(LOCKS, {}).setdefault(selector_id, threading.Lock())


def _current(state: AppState, sel: Selector) -> dict[str, Any]:
    """The state and its probability vector, re-read (and settled) at most every `refresh_seconds`."""
    cache: dict[str, dict[str, Any]] = state.extras.setdefault(CACHE, {})
    entry = cache.get(sel.id)
    if entry is not None and time.monotonic() - entry["at"] < sel.refresh_seconds:
        return entry
    lock = _lock(state, sel.id)
    if not lock.acquire(blocking=entry is None):
        return entry  # type: ignore[return-value]  # another request is refreshing: serve from what we have
    try:
        try:
            bandit_state = settle(state, sel)
        except Exception as exc:
            # settling failed (a lock timeout, a lost race for the first insert): keep serving from
            # the last state, or from the prior, and try again after the refresh interval
            log.warning("bandit %s was not settled: %s", sel.id, type(exc).__name__)
            bandit_state = entry["state"] if entry is not None else live.new_state(sel.arms, sel.algorithm)
        entry = {
            "at": time.monotonic(),
            "state": bandit_state,
            "probs": live.probabilities(bandit_state, sel.floor),
        }
        cache[sel.id] = entry
        return entry
    finally:
        lock.release()


def choose(state: AppState, me: Visitor, surface: str) -> Draw | None:
    """The policy the bandit picks for this request, or None when no selector runs on the surface.
    Crawlers and internal requests get the surface default and teach the bandit nothing."""
    sel = book(state).running_on(surface)
    if sel is None or me.is_bot or me.is_internal:
        return None
    entry = _current(state, sel)
    choice = live.draw(entry["probs"], random.random())
    return Draw(
        sel, choice.arm, choice.propensity, choice.probabilities, int(entry["state"].get("updates", 0))
    )


# ------------------------------------------------------------------ the Lab


def _name(state: AppState, policy_id: str) -> str:
    spec = state.engine.book.policies.get(policy_id)
    return spec.name if spec is not None else policy_id


def summary(db: Session, state: AppState, sel: Selector) -> dict[str, Any]:
    """Per arm: how often it was served, what was observed, and the probability it is served next."""
    rows = list(db.execute(select(BanditState).where(BanditState.policy_id == sel.id)).scalars())
    bandit_state = _state_of(sel, rows)
    simulated = _simulated_of(sel, rows)
    probs = live.probabilities(bandit_state, sel.floor)
    posterior = live.posterior_summary(bandit_state)
    cursor = _cursor_of(rows)
    arms = []
    for arm in sel.arms:
        post = posterior[arm]
        arms.append(
            {
                "arm": arm,
                "name": _name(state, arm),
                "pulls": int(post["pulls"]),
                "simulated": simulated[arm],
                "weight": post["weight"],
                "mean": post["mean"],
                "low": post["low"],
                "high": post["high"],
                "probability": probs[arm],
            }
        )
    return {
        **sel.to_json(),
        "updates": int(bandit_state.get("updates", 0)),
        "settled_until": cursor.isoformat() if cursor is not None else None,
        "arms": arms,
    }


def live_section(db: Session, state: AppState) -> dict[str, Any] | None:
    selectors = [s for s in book(state).selectors.values() if s.running]
    if not selectors:
        return None
    blocks: list[dict[str, Any]] = [
        {
            "type": "note",
            "tone": "warning",
            "text": "Illustrative only: far too little traffic. This is the state of the bandit that runs on "
            "this deployment, learned from whoever visited it. With a handful of visitors the intervals "
            "below are wide and say nothing about which policy is better.",
        }
    ]
    for sel in selectors:
        data = summary(db, state, sel)
        total = sum(a["pulls"] for a in data["arms"])
        simulated = sum(a["simulated"] for a in data["arms"])
        forget = (
            "never forgets"
            if sel.half_life_updates is None
            else f"old evidence counts half after {sel.half_life_updates:,.0f} observations"
        )
        blocks.append({
            "type": "kv",
            "title": f"{sel.name} ({sel.id})",
            "rows": [
                ["Surface", sel.surface],
                ["Algorithm", f"{sel.algorithm}, every arm keeps at least {sel.floor:.0%}, {forget}"],
                ["Reward", f"{sel.reward}, counted {sel.window_minutes:g} minutes after the impression"],
                ["Observations counted", f"{total:,}" + (f" ({simulated:,} from simulated visitors)" if simulated else "")],
                ["Settled up to", data["settled_until"] or "nothing settled yet"],
            ],
        })  # fmt: skip
        blocks.append({
            "type": "table",
            "title": f"{sel.id}: arms",
            "columns": [
                {"key": "name", "label": "Policy", "format": "text", "align": "left"},
                {"key": "pulls", "label": "Times served (counted)", "format": "integer", "align": "right"},
                {"key": "mean", "label": "Reward rate [95% credible interval]", "format": "ci", "align": "right"},
                {"key": "probability", "label": "Chance to serve the next request", "format": "percent", "align": "right"},
            ],
            "rows": [
                {
                    "name": f"{a['name']} ({a['arm']})",
                    "pulls": a["pulls"],
                    "mean": {"value": a["mean"], "ci_low": a["low"], "ci_high": a["high"]},
                    "probability": a["probability"],
                }
                for a in data["arms"]
            ],
            "caption": "The reward rate is the posterior of a Beta-Bernoulli model starting from a uniform prior, "
            "so an arm that was never served shows 0.5 with the widest interval. For Exp3 the interval is not "
            "what drives the choice.",
        })  # fmt: skip
    return {
        "id": "live",
        "title": "The live policy-selection bandit (real visitors, illustrative only)",
        "text": "What the store is running now. An explicit policy choice in the Lab and a running experiment on "
        "the same surface both take precedence over the bandit; crawlers are never given a draw.",
        "blocks": blocks,
    }


def with_live(db: Session, state: AppState, data: dict[str, Any]) -> dict[str, Any]:
    """The stored (simulated) document plus the live section. The stored document is served as it is
    if the live part cannot be built."""
    try:
        with db.begin_nested():  # a failed query must not poison the request's transaction
            section = live_section(db, state)
    except Exception as exc:
        log.warning("live bandit section skipped: %s", type(exc).__name__)
        return data
    if section is None or not isinstance(data.get("sections"), list):
        return data
    return {**data, "sections": [*data["sections"], section]}


__all__ = ["Draw", "book", "choose", "live_section", "load", "settle", "summary", "with_live"]
