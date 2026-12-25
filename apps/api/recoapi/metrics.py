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
REC_EMPTY = Counter(
    "reco_empty_slates_total",
    "Requests that produced no items, by reason: not_applicable (the rail is hidden by design), "
    "no_candidates, no_policy",
    ["surface", "reason"],
)
OUTCOMES = Counter("reco_outcomes_total", "Outcome events recorded", ["event_type"])
STREAM_EVENTS = Counter(
    "reco_stream_events_total",
    "Events handed to the stream, by what happened to them (queued, delivered, failed, dropped, error)",
    ["kind", "result"],
)
MODELS_LOADED = Gauge("reco_models_loaded", "Models held in memory")
# champion / challenger rollouts (configs/rollout.yaml)
CANARY_STATE = Gauge("reco_canary_state", "Canary per surface: 0 off, 1 running, 2 rolled back", ["surface"])
CANARY_REQUESTS = Counter(
    "reco_canary_requests_total", "Requests decided by a canary", ["surface", "arm", "outcome"]
)
CANARY_ROLLBACKS = Counter("reco_canary_rollbacks_total", "Canaries that turned themselves off", ["surface"])
SHADOW_REQUESTS = Counter(
    "reco_shadow_requests_total", "Shadow requests by what became of them", ["surface", "outcome"]
)
SHADOW_LATENCY = Histogram(
    "reco_shadow_seconds", "Engine time for one shadow slate", ["surface", "policy"],
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5),
)  # fmt: skip
SHADOW_QUEUE = Gauge("reco_shadow_queue_depth", "Shadow requests waiting for the worker")
