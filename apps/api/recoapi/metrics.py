"""Prometheus metrics, defined once so any module can record them."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter("reco_http_requests_total", "HTTP requests", ["method", "route", "status"])
LATENCY = Histogram(
    "reco_http_request_seconds", "HTTP request latency", ["route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.15, 0.25, 0.5, 1.0, 2.5, 5.0),
)  # fmt: skip
REC_LATENCY = Histogram(
    "reco_recommend_seconds", "Engine time for one slate", ["surface", "policy"],
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5),
)  # fmt: skip
REC_SERVED = Counter("reco_slates_total", "Slates served", ["surface", "policy", "fallback"])
REC_EMPTY = Counter("reco_empty_slates_total", "Requests that produced no items", ["surface"])
OUTCOMES = Counter("reco_outcomes_total", "Outcome events recorded", ["event_type"])
MODELS_LOADED = Gauge("reco_models_loaded", "Models held in memory")
