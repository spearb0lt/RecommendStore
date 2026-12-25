"""Optional OpenTelemetry spans around the stages of a recommendation.

The serving path must run with the core dependencies only, so nothing here is required: without
the `opentelemetry-api` package `span` is a context manager that does nothing, and with the
package but no configured exporter the API hands out non-recording spans. Spans are recorded only
when the gateway has installed a tracer provider (apps/api/recoapi/tracing.py), which it does when
`OTEL_EXPORTER_OTLP_ENDPOINT` is set.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, TypeVar

try:  # the API package alone; the SDK and the exporter live in the `mlops` dependency group
    from opentelemetry import trace as _trace
except ImportError:  # pragma: no cover - exercised by the core-only CI job
    _trace = None

TRACER_NAME = "reco.serving"
F = TypeVar("F", bound=Callable[..., Any])
_tracer: Any = None


def configure(provider: Any | None) -> None:
    """Record spans with `provider` (None goes back to the process-wide provider, which records
    nothing unless something set one). The gateway calls this once at start-up."""
    global _tracer
    _tracer = None if _trace is None else _trace.get_tracer(TRACER_NAME, tracer_provider=provider)


def available() -> bool:
    return _trace is not None


@contextmanager
def span(name: str, **attributes: Any) -> Iterator[Any]:
    """A span named `name` under the current one. Yields the span, or None when tracing is absent.

    Attribute values that are None are left out (OpenTelemetry has no null attribute)."""
    if _trace is None:
        yield None
        return
    if _tracer is None:
        configure(None)
    with _tracer.start_as_current_span(name) as current:
        if current.is_recording():
            for key, value in attributes.items():
                if value is not None:
                    current.set_attribute(key, value)
        yield current


def annotate(current: Any, **attributes: Any) -> None:
    """Set attributes on a span from `span(...)`; a no-op for None or a non-recording span."""
    if current is None or not current.is_recording():
        return
    for key, value in attributes.items():
        if value is not None:
            current.set_attribute(key, value)


def traced(name: str) -> Callable[[F], F]:
    """Decorator: run the function inside a span named `name`."""

    def wrap(fn: F) -> F:
        @functools.wraps(fn)
        def inner(*args: Any, **kwargs: Any) -> Any:
            with span(name):
                return fn(*args, **kwargs)

        return inner  # type: ignore[return-value]

    return wrap
