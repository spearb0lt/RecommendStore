"""Distributed tracing for the gateway (OpenTelemetry), part of the local MLOps profile.

Off unless `OTEL_EXPORTER_OTLP_ENDPOINT` is set: the live demo and the tests run without it. When
it is set, every request becomes a trace: one server span from the FastAPI instrumentation, and
under it the engine's own spans (`reco.recommend` with `reco.retrieve`, `reco.rank`, `reco.rerank`
and `reco.explore`; see reco/serving/tracing.py) and `reco.log_impression`. Spans leave in batches
over OTLP/HTTP to a collector (the `observability` Compose profile runs Jaeger for this).

Spans carry the surface, the policy, counts and the request id. They never carry a visitor id, a
cookie, a header or a request body.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI

from reco.serving import tracing as serving_tracing
from recoapi.settings import Settings

log = logging.getLogger("recoapi.tracing")
EXCLUDED_URLS = "healthz,readyz,metrics"  # probes and scrapes would drown the real requests


def install(app: FastAPI, settings: Settings, exporter: Any | None = None) -> Any | None:
    """Instrument `app`. Returns the tracer provider, or None when tracing stays off.

    `exporter` is for tests: spans go to it synchronously and no endpoint is needed. Must be called
    before the app serves its first request (the instrumentation adds a middleware)."""
    endpoint = settings.otel_exporter_otlp_endpoint.strip()
    if exporter is None and not endpoint:
        return None
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
        from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
    except ImportError:
        log.warning("OTEL_EXPORTER_OTLP_ENDPOINT is set but the mlops dependency group is not installed")
        return None
    provider = TracerProvider(
        resource=Resource.create(
            {
                "service.name": settings.otel_service_name,
                "service.version": app.version,
                "deployment.environment": settings.reco_profile,
            }
        ),
        sampler=ParentBased(TraceIdRatioBased(settings.otel_traces_sample_rate)),
    )
    if exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    else:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            target = endpoint.rstrip("/")
            if not target.endswith("/v1/traces"):
                target += "/v1/traces"
            # a bounded queue that drops when the collector is away: tracing never blocks a request
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=target, timeout=5)))
        except Exception as exc:  # a bad address must not stop the API
            log.warning("could not create the trace exporter: %s", type(exc).__name__)
            return None
    FastAPIInstrumentor.instrument_app(
        app, tracer_provider=provider, excluded_urls=EXCLUDED_URLS, exclude_spans=["receive", "send"]
    )
    serving_tracing.configure(provider)
    app.state.tracer_provider = provider
    if exporter is None:
        log.info("traces are sent to %s", endpoint)
    return provider


def shutdown(app: FastAPI) -> None:
    """Flush what is queued and stop the exporter thread."""
    provider = getattr(app.state, "tracer_provider", None)
    if provider is None:
        return
    app.state.tracer_provider = None
    serving_tracing.configure(None)
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.uninstrument_app(app)
        provider.shutdown()
    except Exception as exc:  # pragma: no cover - a collector that went away during shutdown
        log.warning("trace exporter did not shut down cleanly: %s", type(exc).__name__)
