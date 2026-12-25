"""The load-test runner against an in-process transport, and what can be checked of the Locust file
without Locust: that it parses and takes its traffic mix from the scenario the runner does run."""

from __future__ import annotations

import ast
import json
import random
import sys
import threading
import time
from collections import Counter

import httpx
import pytest

from reco import config
from reco.ops import loadtest as lt
from reco.ops.loadtest import Pacer, Result, Sample

LOADTEST = config.ROOT / "loadtest"


class FakeStore:
    """Answers the routes the scenario calls with bodies of the right shape."""

    def __init__(self, fail: dict[str, int] | None = None, unreachable: str | None = None) -> None:
        self.fail = fail or {}
        self.unreachable = unreachable
        self.agents: Counter = Counter()
        self.calls: Counter = Counter()
        self.lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        with self.lock:
            self.agents[request.headers.get("user-agent", "")] += 1
            self.calls[f"{request.method} {path}"] += 1
        if self.unreachable and path.startswith(self.unreachable):
            raise httpx.ConnectError("refused", request=request)
        for prefix, status in self.fail.items():
            if path.startswith(prefix):
                return httpx.Response(status, json={"detail": "planted"})
        rail = {"request_id": "req-1", "items": [{"item": {"id": i}, "position": i - 1} for i in range(1, 7)]}
        if path == "/v1/home":
            return httpx.Response(200, json={"rails": [rail, rail]})
        if path == "/v1/departments":
            return httpx.Response(200, json=[{"slug": "books"}, {"slug": "toys"}])
        if path == "/v1/items":
            return httpx.Response(
                200, json={"request_id": "req-2", "items": [{"id": i} for i in range(10, 40)]}
            )
        if path == "/v1/search":
            return httpx.Response(200, json={"request_id": None, "items": [{"id": 50}, {"id": 51}]})
        if path == "/v1/recommendations":
            return httpx.Response(200, json=rail)
        if path == "/v1/events":
            return httpx.Response(202, json={"accepted": len(json.loads(request.content)["events"])})
        if path == "/v1/cart/lines" and request.method == "POST":
            return httpx.Response(201, json={"lines": []})
        if path.startswith("/v1/cart/lines/") and request.method == "DELETE":
            return httpx.Response(204)
        if path == "/v1/cart":
            return httpx.Response(200, json={"lines": []})
        if path.startswith("/v1/items/"):
            return httpx.Response(200, json={"id": int(path.rsplit("/", 1)[1])})
        return httpx.Response(404, json={"detail": "no such route"})


def go(store: FakeStore, **kwargs) -> Result:
    kwargs = {"threads": 3, "seconds": 0.6, "rps": 0, "seed": 1} | kwargs
    return lt.run("http://store.test", transport=httpx.MockTransport(store), **kwargs)


def test_the_runner_plays_the_scenario_and_records_every_request():
    store = FakeStore()
    result = go(store)
    assert len(result.samples) == sum(store.calls.values()) > 50
    assert set(store.agents) == {"recommendstore-loadtest-bot/1.0"}  # every request is flagged as a crawler
    assert not any(call.endswith(" 404") for call in store.calls)
    names = {s.name for s in result.samples}
    # route templates, never one line per product
    assert {"GET /v1/home", "GET /v1/items", "GET /v1/items/{id}", "POST /v1/events"} <= names
    assert "GET /v1/recommendations?surface=pdp_similar" in names
    assert not any(name.rsplit("/", 1)[-1].isdigit() for name in names)
    assert all(s.status in (200, 201, 202, 204) and s.seconds >= 0 for s in result.samples)
    assert set(result.journeys) <= {"home", "listing", "product", "add_to_cart", "search"}
    assert result.journeys["product"] > 0 and result.threads == 3 and 0.5 < result.elapsed < 5.0

    summary = lt.summarise(result)
    assert summary["requests"] == len(result.samples) and summary["error_rate"] == 0.0
    assert summary["rps"] == pytest.approx(len(result.samples) / result.elapsed, abs=0.01)
    assert sum(row["requests"] for row in summary["endpoints"]) == summary["requests"]
    assert [row["endpoint"] for row in summary["endpoints"]] == sorted(names)
    assert set(summary["statuses"]) <= {"200", "201", "202", "204"}


def test_failures_are_counted_not_raised():
    result = go(FakeStore(fail={"/v1/search": 500, "/v1/items": 429}, unreachable="/v1/departments"))
    summary = lt.summarise(result)
    rows = {row["endpoint"]: row for row in summary["endpoints"]}
    assert rows["GET /v1/search"]["error_rate"] == 1.0
    assert rows["GET /v1/items"]["error_rate"] == 1.0
    assert rows["GET /v1/departments"]["error_rate"] == 1.0  # no response at all
    assert rows["GET /v1/home"]["error_rate"] == 0.0
    assert {"500", "429", "no response"} <= set(summary["statuses"])
    assert 0.0 < summary["error_rate"] < 1.0
    assert summary["overall"]["errors"] == sum(row["errors"] for row in summary["endpoints"])


def test_pacing_caps_the_request_rate():
    store = FakeStore()
    result = go(store, threads=4, seconds=1.0, rps=20)
    assert 10 <= len(result.samples) <= 21  # one slot every 50 ms for a second, whatever the thread count
    flat_out = go(FakeStore(), threads=4, seconds=1.0, rps=0)
    assert len(flat_out.samples) > 3 * len(result.samples)


def test_pacer_slots():
    pacer = Pacer(50)
    start = time.monotonic()
    deadline = start + 5
    assert all(pacer.wait(deadline) for _ in range(6))
    assert 0.08 <= time.monotonic() - start < 1.0  # five intervals of 20 ms after the first slot
    assert Pacer(1).wait(time.monotonic() - 1) is False  # the run is over
    pacer = Pacer(0.5)
    assert pacer.wait(time.monotonic() + 1) is True  # the first slot is now
    assert pacer.wait(time.monotonic() + 1) is False  # the next one is two seconds away: past the deadline
    free = Pacer(0)
    assert free.interval == 0.0 and free.wait(time.monotonic() + 1) and not free.wait(time.monotonic() - 1)


def test_summary_percentiles_by_hand():
    samples = [Sample("a", ms / 1000.0, 200) for ms in range(1, 101)]  # 1 .. 100 ms
    samples += [
        Sample("b", 0.5, 500),
        Sample("b", 0.25, 0),
        Sample("b", 0.125, 200),
        Sample("b", 0.0625, 404),
    ]
    summary = lt.summarise(Result(samples, 10.0, 2, 10.0, 8.0, "http://x", "ua", Counter(home=3)))
    a, b = summary["endpoints"]
    assert (a["requests"], a["errors"], a["p50_ms"], a["p95_ms"], a["p99_ms"], a["max_ms"]) == (
        100,
        0,
        50.0,
        95.0,
        99.0,
        100.0,
    )
    assert (b["requests"], b["errors"], b["error_rate"], b["max_ms"]) == (4, 3, 0.75, 500.0)
    assert b["p99_ms"] == 500.0  # nearest rank: with four requests the p99 is the slowest one
    assert summary["rps"] == 10.4 and summary["error_rate"] == pytest.approx(3 / 104)
    assert summary["statuses"] == {"no response": 1, "200": 101, "404": 1, "500": 1}
    empty = lt.summarise(Result([], 1.0, 1, 1.0, 0.0, "http://x", "ua"))
    assert empty["requests"] == 0 and empty["overall"]["p50_ms"] is None and empty["endpoints"] == []


def test_lab_document_states_the_conditions():
    summary = lt.summarise(go(FakeStore(), rps=40, seconds=0.5))
    doc = lt.lab_document(summary, note="measured on a laptop that was also training a model")
    assert doc["kind"] == "loadtest"
    data = doc["data"]
    assert "Measured on a laptop that was also training a model." in data["summary"]
    assert data["badges"] == [{"label": "Synthetic traffic", "tone": "warning"}]
    results, conditions = data["sections"]
    assert [b["type"] for b in results["blocks"]] == ["cards", "table", "note"]
    assert "the rate that was asked for" in results["blocks"][2]["text"]
    kv = dict(conditions["blocks"][0]["rows"])
    assert kv["Conditions"] == "measured on a laptop that was also training a model"
    assert kv["Pacing"] == "paced at 40 requests a second in total" and kv["Visitors (threads)"] == "3"
    assert "crawler" in kv["User agent"]
    json.dumps(doc, allow_nan=False)
    unpaced = lt.lab_document(lt.summarise(go(FakeStore(), seconds=0.2)))
    assert "not paced" in unpaced["data"]["sections"][0]["blocks"][2]["text"]
    assert "Conditions" not in dict(unpaced["data"]["sections"][1]["blocks"][0]["rows"])


def test_the_scenario_uses_the_standard_library_only_and_its_weights_hold():
    scenario = lt.load_scenario()
    tree = ast.parse((LOADTEST / "scenario.py").read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert imported <= set(sys.stdlib_module_names), imported  # Locust imports this file: no project import
    weights = {journey.__name__: weight for journey, weight in scenario.JOURNEYS}
    assert weights == {"home": 4, "listing": 3, "product": 5, "add_to_cart": 1, "search": 1}
    rng = random.Random(0)
    drawn = Counter(scenario.choose(rng).__name__ for _ in range(14_000))
    for name, weight in weights.items():
        assert drawn[name] == pytest.approx(1000 * weight, rel=0.15), name
    memory = scenario.Memory(random.Random(0))
    assert memory.pick() is None
    for i in range(300):
        memory.remember(i, "r", 0)
    assert len(memory.seen) == 200 and memory.seen[0][0] == 100  # bounded: the oldest are forgotten
    with pytest.raises(FileNotFoundError):
        lt.load_scenario(LOADTEST / "missing.py")


def test_the_locust_file_parses_and_takes_its_mix_from_the_scenario():
    """Locust is not installed, so the file is never imported here. UNVERIFIED beyond this."""
    source = (LOADTEST / "locustfile.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert "UNVERIFIED" in ast.get_docstring(tree)
    froms = {
        node.module: [a.name for a in node.names]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }
    assert set(froms["locust"]) == {"HttpUser", "between"}
    attributes = {
        f"{node.value.id}.{node.attr}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
    }
    assert {"scenario.JOURNEYS", "scenario.USER_AGENT", "scenario.Memory"} <= attributes
    visitor = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "StoreVisitor"
    )
    assert [base.id for base in visitor.bases] == ["HttpUser"]
    assigned = {t.id for node in visitor.body if isinstance(node, ast.Assign) for t in node.targets}
    assert {"tasks", "wait_time"} <= assigned
    # the adapter offers exactly what the scenario's client protocol asks for
    adapter = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "LocustClient"
    )
    methods = {
        node.name: [a.arg for a in node.args.args]
        for node in adapter.body
        if isinstance(node, ast.FunctionDef)
    }
    assert methods["get"] == ["self", "name", "path", "params"]
    assert methods["post"] == ["self", "name", "path", "json"] and methods["delete"] == [
        "self",
        "name",
        "path",
    ]
