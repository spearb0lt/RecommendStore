"""Tracing: off by default; when on, one trace per request with the engine's stages under the server
span, the decision's identifiers on it, and nothing that identifies the shopper."""

from __future__ import annotations

import pytest

pytest.importorskip("opentelemetry.sdk", reason="tracing needs the mlops dependency group")
pytest.importorskip("opentelemetry.instrumentation.fastapi")

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from recoapi import tracing
from recoapi.settings import Settings

from reco.serving import tracing as serving_tracing
from reco.serving.engine import RecContext

STAGES = {"reco.retrieve", "reco.rerank", "reco.explore"}


def ok(resp, status: int = 200):
    assert resp.status_code == status, f"{resp.status_code}: {resp.text[:400]}"
    return resp.json()


@pytest.fixture()
def traced(api):
    exporter = InMemorySpanExporter()
    provider = tracing.install(api.app, api.app_state.settings, exporter=exporter)
    assert provider is not None
    api.app.middleware_stack = None  # the fixture's app has started; rebuild the stack with tracing in it
    yield api, exporter
    tracing.shutdown(api.app)
    api.app.middleware_stack = None


def by_name(spans):
    out: dict[str, list] = {}
    for s in spans:
        out.setdefault(s.name, []).append(s)
    return out


def test_off_without_an_endpoint(api):
    settings = Settings(session_secret="test-secret-value", otel_exporter_otlp_endpoint="")
    assert tracing.install(api.app, settings) is None
    assert getattr(api.app.state, "tracer_provider", None) is None
    assert not getattr(api.app, "_is_instrumented_by_opentelemetry", False)
    with serving_tracing.span("reco.recommend", **{"reco.surface": "home_for_you"}) as sp:
        assert sp is not None and not sp.is_recording()  # nothing is recorded, nothing is exported
    ok(api.get("/v1/recommendations", params={"surface": "home_trending", "k": 4}))


def test_a_request_is_one_trace_with_the_engine_stages(traced):
    api, exporter = traced
    rail = ok(api.get("/v1/recommendations", params={"surface": "home_trending", "k": 6}))
    spans = exporter.get_finished_spans()
    names = by_name(spans)
    assert len({s.context.trace_id for s in spans}) == 1  # one request, one trace

    (server,) = [s for s in spans if s.parent is None]
    assert server.name == "GET /v1/recommendations" and server.kind.name == "SERVER"
    assert server.attributes["http.route"] == "/v1/recommendations"
    assert server.resource.attributes["service.name"] == "recommendstore-api"

    (rec,) = names["reco.recommend"]
    assert rec.attributes["reco.surface"] == "home_trending"
    assert rec.attributes["reco.request_id"] == rail["request_id"]
    assert rec.attributes["reco.policy"] == rail["policy"]["id"]
    assert rec.attributes["reco.items"] == len(rail["items"]) == 6
    assert rec.attributes["reco.fallback_used"] is False
    assert rec.attributes["reco.latency_ms"] > 0
    for stage in STAGES:
        (child,) = names[stage]
        assert child.parent.span_id == rec.context.span_id
        assert rec.start_time <= child.start_time <= child.end_time <= rec.end_time
    assert names["reco.retrieve"][0].attributes["reco.candidates"] >= 6
    assert "reco.rank" not in names  # this policy has no learned ranker
    (logged,) = names["reco.log_impression"]
    assert logged.context.trace_id == rec.context.trace_id and logged.start_time >= rec.end_time


def test_spans_do_not_identify_the_shopper(traced):
    api, exporter = traced
    ok(api.get("/v1/recommendations", params={"surface": "home_trending", "k": 4}))
    visitor = ok(api.get("/v1/session"))["visitor_id"]
    cookies = {v for v in api.cookies.values() if v}
    assert visitor and cookies
    for s in exporter.get_finished_spans():
        for key, value in s.attributes.items():
            text = str(value)
            assert visitor not in text, (s.name, key)
            assert not any(c in text for c in cookies), (s.name, key)
            assert "cookie" not in key.lower() and "header" not in key.lower()


def test_probes_and_scrapes_are_not_traced(traced):
    api, exporter = traced
    ok(api.get("/healthz"))
    api.get("/readyz")
    assert api.get("/metrics").status_code == 200
    assert exporter.get_finished_spans() == ()


def test_shutdown_stops_recording(traced):
    api, exporter = traced
    tracing.shutdown(api.app)
    api.app.middleware_stack = None
    ok(api.get("/v1/recommendations", params={"surface": "home_trending", "k": 4}))
    assert exporter.get_finished_spans() == ()
    tracing.shutdown(api.app)  # a second call is harmless


def test_engine_spans_without_the_gateway(tiny_engine):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    serving_tracing.configure(provider)
    try:
        slate = tiny_engine.recommend(RecContext(surface="home_trending", k=5, seed=3))
    finally:
        serving_tracing.configure(None)
    names = by_name(exporter.get_finished_spans())
    (rec,) = names["reco.recommend"]
    assert rec.parent is None and rec.attributes["reco.request_id"] == slate.request_id
    assert set(names) >= STAGES
    # and the traced engine decides exactly what the untraced one does
    again = tiny_engine.recommend(RecContext(surface="home_trending", k=5, seed=3))
    assert again.items == slate.items and again.propensities == slate.propensities


def test_without_the_api_package_spans_are_noops(tiny_engine, monkeypatch):
    monkeypatch.setattr(serving_tracing, "_trace", None)
    assert serving_tracing.available() is False
    with serving_tracing.span("anything", a=1) as sp:
        assert sp is None
        serving_tracing.annotate(sp, b=2)
    assert tiny_engine.recommend(RecContext(surface="home_trending", k=5, seed=3)).items
