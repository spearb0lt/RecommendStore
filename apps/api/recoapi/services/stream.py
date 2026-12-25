"""The event stream of the local MLOps profile (reco/stream): attach it at start-up, close it at exit.

Without `RECO_KAFKA_BOOTSTRAP` nothing is attached and the API has no stream at all, which is the
state of the live demo and of every test. With it, events that were committed to the database are
also handed to a Kafka producer. The API starts and serves whether or not the broker is reachable.
"""

from __future__ import annotations

import logging

from recoapi import metrics
from recoapi.state import AppState

log = logging.getLogger("recoapi.stream")
SINK = "sink"  # key in AppState.extras; tests put their own sink there


def _count(kind: str, result: str) -> None:
    metrics.STREAM_EVENTS.labels(kind, result).inc()


def install(state: AppState) -> bool:
    """Attach a Kafka sink when a broker is configured. Returns whether one was attached."""
    bootstrap = state.settings.reco_kafka_bootstrap.strip()
    if not bootstrap or SINK in state.extras:
        return False
    try:
        from reco.stream.sink import kafka_sink

        state.extras[SINK] = kafka_sink(bootstrap, on_result=_count)
    except ImportError:
        log.warning("RECO_KAFKA_BOOTSTRAP is set but the mlops dependency group is not installed; no stream")
        return False
    except Exception as exc:  # a bad address must not stop the API
        log.warning("could not create the stream producer: %s", type(exc).__name__)
        return False
    log.info("events are also sent to the stream at %s", bootstrap)
    return True


def shutdown(state: AppState) -> None:
    sink = state.extras.pop(SINK, None)
    close = getattr(sink, "close", None)
    if callable(close):
        close(3.0)


def stats(state: AppState) -> dict[str, dict[str, int]] | None:
    sink = state.extras.get(SINK)
    read = getattr(sink, "stats", None)
    return read() if callable(read) else None
