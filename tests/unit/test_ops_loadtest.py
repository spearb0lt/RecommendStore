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


def test_simulated_visitors_are_not_crawlers_and_are_replaced():
    """`reco ops traffic`: a user agent the API does not take for a crawler, and many short visits."""
    from recoapi import security

    assert security.is_bot(load_scenario_agent()) and not security.is_bot(lt.SIMULATED_AGENT)
    store = FakeStore()
    result = go(store, threads=2, user_agent=lt.SIMULATED_AGENT, journeys_per_visitor=3)
    assert set(store.agents) == {lt.SIMULATED_AGENT}
    done = sum(result.journeys.values())
    # every visitor plays at most three journeys, so there are at least a third as many visitors
    assert result.visitors >= max(2, done // 3) and result.visitors > 2
    assert lt.summarise(result)["visitors"] == result.visitors
    assert go(FakeStore(), threads=2).visitors == 2  # the load test keeps one visitor per thread


def test_a_run_whose_visitors_kept_no_cookie_is_reported():
    """The API names a visitor by a cookie. Found on a recorded run: under the live profile the cookie
    is Secure, a client on plain http never sends it back, and every request was a new visitor."""

    class CookieStore(FakeStore):
        def __init__(self, cookie: str) -> None:
            super().__init__()
            self.cookie = cookie
            self.returned = 0

        def __call__(self, request: httpx.Request) -> httpx.Response:
            self.returned += int("rs_session" in request.headers.get("cookie", ""))
            response = super().__call__(request)
            response.headers["set-cookie"] = self.cookie
            return response

    kept = CookieStore("rs_session=abc.def; Path=/; HttpOnly; SameSite=lax")
    result = go(kept, threads=2, journeys_per_visitor=3)
    assert result.cookieless == 0 and kept.returned > 0

    secure = CookieStore("rs_session=abc.def; Path=/; HttpOnly; SameSite=lax; Secure")
    result = go(secure, threads=2, journeys_per_visitor=3)  # the base address is http://
    # every visitor that got to a second request (the last one of a thread may be cut off by the clock)
    assert secure.returned == 0 and result.visitors >= result.cookieless >= result.visitors - 2 > 0
    assert lt.summarise(result)["cookieless_visitors"] == result.cookieless


def load_scenario_agent() -> str:
    return lt.load_scenario().USER_AGENT


def test_the_traffic_command_refuses_without_the_operator_token(monkeypatch):
    """Without INTERNAL_TOKEN the gateway cannot label the visitors, so nothing is sent."""
    from typer.testing import CliRunner

    from reco import config as reco_config
    from reco.ops.cli import app

    monkeypatch.setattr(reco_config, "local_setting", lambda name: None)
    result = CliRunner().invoke(app, ["traffic", "--seconds", "1", "--base-url", "http://127.0.0.1:9"])
    assert result.exit_code == 2 and "INTERNAL_TOKEN" in result.output


def test_the_label_header_is_sent_and_its_echo_is_counted():
    class Labelling(FakeStore):
        def __init__(self) -> None:
            super().__init__()
            self.tokens: set[str] = set()

        def __call__(self, request: httpx.Request) -> httpx.Response:
            self.tokens.add(request.headers.get(lt.SIMULATED_HEADER, ""))
            response = super().__call__(request)
            if request.headers.get(lt.SIMULATED_HEADER) == "operator-token":
                response.headers[lt.SIMULATED_HEADER] = "1"
            return response

    store = Labelling()
    result = go(store, threads=2, journeys_per_visitor=3, headers={lt.SIMULATED_HEADER: "operator-token"})
    assert store.tokens == {"operator-token"}
    assert result.visitors >= result.labelled >= result.visitors - 2 > 0
    assert go(Labelling(), threads=2, journeys_per_visitor=3).labelled == 0  # the load test sends no label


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


LOCUST_STATS = """Type,Name,Request Count,Failure Count,Median Response Time,Average Response Time,Min Response Time,Max Response Time,Average Content Size,Requests/s,Failures/s,50%,66%,75%,80%,90%,95%,98%,99%,99.9%,99.99%,100%
GET,GET /v1/home,300,3,260,320.5,86.1,912.75,9000.0,3.5,0.03,260,330,420,460,600,700,760,870,910,910,910
POST,POST /v1/events,700,0,43,50.2,12.0,371.2,20.0,8.2,0.0,43,53,63,72,91,100,130,150,370,370,370
,Aggregated,1000,3,63,109.3,4.7,912.75,6498.5,11.7,0.03,63,97,130,160,260,380,510,630,900,910,910
"""
LOCUST_HISTORY = """Timestamp,User Count,Type,Name,Requests/s,Failures/s,50%,66%,75%,80%,90%,95%,98%,99%,99.9%,99.99%,100%,Total Request Count,Total Failure Count,Total Median Response Time,Total Average Response Time,Total Min Response Time,Total Max Response Time,Total Average Content Size
1798226002,0,,Aggregated,0.000000,0.000000,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,0,0,0,0.0,0,0,0
1798226003,5,GET,GET /v1/home,1.0,0.0,200,200,200,200,200,200,200,200,200,200,200,5,0,200,200.0,100,300,9000
1798226050,20,,Aggregated,10.0,0.0,60,90,120,150,250,370,500,620,890,900,900,500,1,60,100.0,5,900,6000
1798226092,20,,Aggregated,11.7,0.03,63,97,130,160,260,380,510,630,900,910,910,1000,3,63,109.3,4,912,6498
"""


def test_a_locust_run_is_read_from_its_csv_and_put_on_the_page(tmp_path):
    """The column names are the ones Locust 2.48 writes (copied from a real run of the Locust file)."""
    prefix = tmp_path / "run"
    (tmp_path / "run_stats.csv").write_text(LOCUST_STATS, encoding="utf-8")
    (tmp_path / "run_stats_history.csv").write_text(LOCUST_HISTORY, encoding="utf-8")
    found = lt.locust_summary(prefix, note="twenty users on a busy laptop")
    assert (found["requests"], found["users"], found["elapsed_s"], found["rps"]) == (1000, 20, 90.0, 11.7)
    assert found["error_rate"] == pytest.approx(0.003)
    assert found["overall"] == {
        "endpoint": "all requests", "requests": 1000, "errors": 3, "error_rate": 0.003,
        "p50_ms": 63.0, "p95_ms": 380.0, "p99_ms": 630.0, "max_ms": 912.75,
    }  # fmt: skip
    assert [r["endpoint"] for r in found["endpoints"]] == ["GET /v1/home", "POST /v1/events"]
    assert found["endpoints"][0]["error_rate"] == pytest.approx(0.01)

    alone = lt.lab_document(None, locust=found)
    assert alone["kind"] == "loadtest" and [s["id"] for s in alone["data"]["sections"]] == ["locust"]
    assert "1,000 requests" in alone["data"]["summary"]

    runner = lt.summarise(go(FakeStore()))
    both = lt.lab_document(runner, "a quiet machine", found)
    assert [s["id"] for s in both["data"]["sections"]] == ["results", "locust", "conditions"]
    assert "Locust, separately: 1,000 requests" in both["data"]["summary"]
    section = both["data"]["sections"][1]
    assert ["Conditions", "twenty users on a busy laptop"] in section["blocks"][2]["rows"]
    assert section["blocks"][1]["rows"] == found["endpoints"]

    with pytest.raises(FileNotFoundError):
        lt.locust_summary(tmp_path / "missing")
    with pytest.raises(ValueError, match="nothing to report"):
        lt.lab_document(None)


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
    """Locust lives in the `mlops` dependency group, which the core test job does not install, so
    the file is read here and never imported. A real run is recorded in docs/mlops.md, section 5."""
    source = (LOADTEST / "locustfile.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert "scenario.py" in ast.get_docstring(tree)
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


def test_behind_tls_returns_a_secure_cookie_that_an_http_client_would_keep_to_itself():
    """A live-profile API marks its cookie Secure. Over plain http the client stores it and never
    sends it; `behind_tls` makes the visitor return it, as a browser behind the host's proxy does."""
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("cookie"))
        headers = {}
        if request.headers.get("cookie") is None:
            headers["set-cookie"] = "rs_session=v1.abc; HttpOnly; Path=/; SameSite=lax; Secure"
        return httpx.Response(200, json=[], headers=headers)

    def drive(**options):
        seen.clear()
        result = lt.run(
            "http://api.test",
            threads=1,
            seconds=0.5,
            rps=200,
            transport=httpx.MockTransport(handler),
            **options,
        )
        return lt.summarise(result)

    plain = drive()
    assert plain["cookieless_visitors"] == 1 and all(c is None for c in seen)
    carried = drive(behind_tls=True)
    assert carried["cookieless_visitors"] == 0
    assert seen[0] is None and len(seen) > 2 and all(c == "rs_session=v1.abc" for c in seen[1:])
    # a new visitor starts without the previous one's cookie
    restarted = drive(behind_tls=True, journeys_per_visitor=1)
    assert restarted["visitors"] > 1 and seen.count(None) == restarted["visitors"]
