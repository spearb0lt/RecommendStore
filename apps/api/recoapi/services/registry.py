"""The model registry in the gateway: resolve champion and challenger aliases at start and on reload.

Off unless `RECO_REGISTRY_URI` is set (`local` means the project's own MLflow store). Off, the two
config files decide everything, which is the state of the live demo and of every test. On, the
aliases are laid over the files by `reco.ops.registry.resolve`:

    start    files, then aliases. An unreachable registry leaves the files in charge.
    reload   files again, then aliases, so a removed alias stops applying. A reload that cannot
             read the registry changes nothing: the gateway keeps serving what it served.

What a reload swaps is two references: the surface defaults of the policy book and the rollout
book. A request reads each once, so it sees the old or the new state, never a mix. Canary health
windows of surfaces whose challenger changed are cleared; nothing else is reset.
"""

from __future__ import annotations

import logging
import threading
from datetime import UTC, datetime
from typing import Any

from reco.ops import registry as R
from recoapi.services import rollout as rollout_service
from recoapi.state import AppState

log = logging.getLogger("recoapi.registry")
REGISTRY = "registry"  # key in AppState.extras; tests put their own registry there
BASE = "registry_base"  # what the files said at start: (defaults, rollout book)
STATUS = "registry_status"
_LOCK = threading.Lock()  # one reload at a time


def enabled(state: AppState) -> bool:
    return bool(state.settings.reco_registry_uri.strip()) or REGISTRY in state.extras


def _open(state: AppState) -> Any:
    found = state.extras.get(REGISTRY)
    if found is None:
        uri = state.settings.reco_registry_uri.strip()
        found = R.Registry(None if uri == "local" else uri)
        state.extras[REGISTRY] = found
    return found


def _status(state: AppState, outcome: str, detail: str = "", resolution: R.Resolution | None = None) -> dict:
    previous = state.extras.get(STATUS) or {}
    status = {
        "enabled": True,
        "state": outcome,  # applied | unchanged | unavailable
        "detail": detail,
        "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
        # the address may carry credentials: only its kind is ever reported
        "store": "local" if state.settings.reco_registry_uri.strip() in ("", "local") else "remote",
        "resolved_at": previous.get("resolved_at"),
        "defaults": previous.get("defaults", {}),
        "challengers": previous.get("challengers", {}),
        "applied": previous.get("applied", []),
        "problems": previous.get("problems", []),
    }
    if resolution is not None:
        status.update(resolution.to_json(), resolved_at=status["checked_at"])
    state.extras[STATUS] = status
    return status


def reload(state: AppState) -> dict[str, Any]:
    """Read the aliases and apply them. Never raises: the answer says what happened."""
    if not enabled(state):
        return {"enabled": False, "state": "off", "detail": "RECO_REGISTRY_URI is not set"}
    with _LOCK:
        base = state.extras.get(BASE)
        if base is None:  # first call: remember what the files said, before anything is laid over them
            base = (rollout_service.champions(state), rollout_service.book(state))
            state.extras[BASE] = base
        try:
            entries = _open(state).entries()
        except ImportError:
            log.warning("RECO_REGISTRY_URI is set but MLflow is not installed; the config files decide")
            return _status(state, "unavailable", "MLflow is not installed in this environment")
        except Exception as exc:
            state.extras.pop(REGISTRY, None)  # a fresh client next time
            log.warning("the registry could not be read (%s); nothing was changed", type(exc).__name__)
            return _status(state, "unavailable", f"the registry could not be read ({type(exc).__name__})")
        resolution = R.resolve(entries, state.engine.book, base[0], base[1])
        before = rollout_service.book(state)
        changed = state.engine.book.defaults != resolution.defaults or {
            s: r.to_json() for s, r in before.rollouts.items()
        } != {s: r.to_json() for s, r in resolution.rollouts.rollouts.items()}
        moved = [
            surface
            for surface in set(before.rollouts) | set(resolution.rollouts.rollouts)
            if getattr(before.rollouts.get(surface), "challenger", None)
            != getattr(resolution.rollouts.rollouts.get(surface), "challenger", None)
        ]
        state.engine.book.defaults = dict(resolution.defaults)
        state.extras[rollout_service.BOOK] = resolution.rollouts
        rollout_service.forget_health(state, moved)
        for problem in resolution.problems:
            log.warning("registry: %s", problem)
        log.info(
            "registry resolved: %d alias(es) read, state %s",
            len(entries),
            "applied" if changed else "unchanged",
        )
        return _status(state, "applied" if changed else "unchanged", "", resolution)


def install(state: AppState) -> dict[str, Any] | None:
    return reload(state) if enabled(state) else None


def status(state: AppState) -> dict[str, Any]:
    if not enabled(state):
        return {"enabled": False, "state": "off", "detail": "RECO_REGISTRY_URI is not set"}
    return state.extras.get(STATUS) or {"enabled": True, "state": "not resolved yet", "detail": ""}


def lab_doc(state: AppState) -> dict[str, Any]:
    """The Lab's registry page, from what this gateway is serving right now."""
    live = status(state)
    base = state.extras.get(BASE) or (rollout_service.champions(state), rollout_service.book(state))
    resolution = R.Resolution(
        defaults=rollout_service.champions(state),
        rollouts=rollout_service.book(state),
        applied=list(live.get("applied") or []),
        problems=list(live.get("problems") or []),
    )
    history: dict[str, list[dict[str, Any]]] = {}
    registry = state.extras.get(REGISTRY)
    if registry is not None:
        try:
            for surface in sorted({row["surface"] for row in resolution.applied}):
                history[surface] = registry.versions(surface)
        except Exception as exc:  # the page still shows what is being served
            log.warning("registry versions could not be listed (%s)", type(exc).__name__)
            history = {}
    return R.lab_document(resolution, base[0], base[1], history, live)["data"]
