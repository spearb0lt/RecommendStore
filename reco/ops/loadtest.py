"""A dependency-free load-test runner: threads and httpx, driving loadtest/scenario.py.

Locust is the tool PLAN.md names, and loadtest/locustfile.py is written for it, but Locust is not
a dependency of this project. This runner plays the same journeys with the same weights so the
load test can be run with what is already installed:

    reco ops loadtest --base-url http://127.0.0.1:8000 --threads 4 --seconds 30 --rps 8

Each thread is one visitor with its own cookie jar. `rps` paces the whole run: every request
waits for the next slot of a shared clock, so the total rate cannot exceed it. That keeps a run
under the API's own rate limit (600 requests a minute per address by default) and makes the
result a latency measurement at a known, light load. With `--rps 0` the threads run flat out
(closed loop); do that only against an API started with a higher rate limit, or the run measures
429 responses.

The result is written as the Lab document `loadtest`: requests per second, error rate, and p50,
p95 and p99 per endpoint. Latency is measured at the client and includes the network hop.
"""

from __future__ import annotations

import importlib.util
import random
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx

from reco import config
from reco.ops.rollout import percentile

SCENARIO = config.ROOT / "loadtest" / "scenario.py"

# `reco ops traffic`: generated visitors. The user agent deliberately does NOT match the API's crawler
# pattern, so these requests are enrolled in experiments, canaries and shadows, which is what a
# recorded run of the MLOps loop needs. They are told apart from people by a label: every request
# carries the operator's token in SIMULATED_HEADER, the gateway marks the visitor row it creates as
# simulated, and every event the visitor causes carries `is_simulated`. The gateway answers a
# labelled visitor with the same header set to 1, which is how a run checks that the label took.
SIMULATED_AGENT = "RecommendStoreSimulatedVisitor/1.0 (generated traffic; not a person)"
SIMULATED_HEADER = "x-reco-simulated"


def load_scenario(path: Path | None = None) -> ModuleType:
    """Import loadtest/scenario.py by path (it is not part of the package)."""
    path = Path(path or SCENARIO)
    spec = importlib.util.spec_from_file_location("reco_loadtest_scenario", path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"cannot load the scenario from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class Sample:
    name: str
    seconds: float
    status: int  # 0 when the request raised before a response arrived


class Pacer:
    """A shared clock that hands out one slot every 1 / rps seconds. `wait` blocks until the
    caller's slot. With rps 0 it never waits."""

    def __init__(self, rps: float) -> None:
        self.interval = 1.0 / rps if rps and rps > 0 else 0.0
        self._next = time.monotonic()
        self._lock = threading.Lock()

    def wait(self, deadline: float) -> bool:
        """False if the slot would fall after `deadline` (the run is over)."""
        if self.interval == 0.0:
            return time.monotonic() < deadline
        with self._lock:
            slot = max(self._next, time.monotonic())
            self._next = slot + self.interval
        if slot >= deadline:
            return False
        time.sleep(max(0.0, slot - time.monotonic()))
        return True


class _Stop(Exception):
    pass


class RecordingClient:
    """The client the journeys talk to: one httpx session, every request timed and recorded."""

    def __init__(self, http: httpx.Client, samples: list[Sample], pacer: Pacer, deadline: float) -> None:
        self.http = http
        self.samples = samples
        self.pacer = pacer
        self.deadline = deadline

    def _send(self, name: str, method: str, path: str, **kwargs: Any) -> Any:
        if not self.pacer.wait(self.deadline):
            raise _Stop
        t0 = time.perf_counter()
        try:
            response = self.http.request(method, path, **kwargs)
        except httpx.HTTPError:
            self.samples.append(Sample(name, time.perf_counter() - t0, 0))
            return None
        self.samples.append(Sample(name, time.perf_counter() - t0, response.status_code))
        if response.status_code >= 400:
            return None
        try:
            return response.json()
        except ValueError:
            return None

    def get(self, name: str, path: str, params: dict[str, Any] | None = None) -> Any:
        return self._send(name, "GET", path, params=params)

    def post(self, name: str, path: str, json: dict[str, Any]) -> Any:
        return self._send(name, "POST", path, json=json)

    def delete(self, name: str, path: str) -> Any:
        return self._send(name, "DELETE", path)


@dataclass
class Result:
    samples: list[Sample]
    elapsed: float
    threads: int
    seconds: float
    rps_target: float
    base_url: str
    user_agent: str
    journeys: Counter = field(default_factory=Counter)
    visitors: int = 0  # cookie jars used: one per thread, or more when visitors are replaced
    cookieless: int = 0  # visitors that never sent a cookie back: each request was a new visitor to the API
    labelled: int = 0  # visitors the API answered as simulated (SIMULATED_HEADER: 1) at least once


def run(
    base_url: str,
    threads: int = 4,
    seconds: float = 30.0,
    rps: float = 8.0,
    seed: int = 0,
    transport: httpx.BaseTransport | None = None,
    scenario: ModuleType | None = None,
    timeout: float = 15.0,
    user_agent: str | None = None,
    journeys_per_visitor: int = 0,
    headers: dict[str, str] | None = None,
    behind_tls: bool = False,
) -> Result:
    """Drive the scenario against `base_url` for `seconds` with `threads` visitors at a time.
    `transport` lets a test answer the requests in-process.

    `user_agent` replaces the scenario's crawler user agent. With `journeys_per_visitor` above 0 a
    thread starts over as a new visitor (new cookie jar, empty memory) after that many journeys, so
    a run has many short visits and not a few endless ones; 0 keeps one visitor per thread.
    `headers` are sent with every request (the simulated-visitor label).

    `behind_tls` is for an API under the live profile that is reached over plain http on this
    machine, a container before it has a host: its session cookie is marked `Secure`, which a
    browser behind the host's TLS proxy sends back and an http client does not. With the flag the
    visitor returns the cookie it was given, as that browser would. Never the default: against a
    real host the client must behave as clients do."""
    scenario = scenario or load_scenario()
    agent = user_agent or scenario.USER_AGENT
    pacer = Pacer(rps)
    started = time.monotonic()
    deadline = started + seconds
    per_thread: list[list[Sample]] = [[] for _ in range(threads)]
    journeys: Counter = Counter()
    lock = threading.Lock()

    visitors = [0] * threads
    cookieless = [0] * threads
    labelled = [0] * threads

    def visitor(index: int) -> None:
        rng = random.Random(seed * 1000 + index)
        sent_headers = {**(headers or {}), "user-agent": agent}
        stopped = False
        while not stopped and time.monotonic() < deadline:  # one pass per visitor
            memory = scenario.Memory(rng)
            done = 0
            # [0] requests sent after the API had set a cookie, [1] those of them that carried one
            # back, [2] responses that said "simulated", [3] whether a cookie has been set yet,
            # [4] requests sent at all
            sent = [0, 0, 0, 0, 0]

            def note(request: httpx.Request, sent: list[int] = sent) -> None:
                sent[4] += 1
                sent[0] += sent[3]
                sent[1] += int(sent[3] and "cookie" in request.headers)

            carried: dict[str, str] = {}  # behind_tls: the cookies this visitor was given

            def answered(
                response: httpx.Response, sent: list[int] = sent, carried: dict[str, str] = carried
            ) -> None:
                sent[2] += int(response.headers.get(SIMULATED_HEADER) == "1")
                sent[3] = sent[3] or int("set-cookie" in response.headers)
                if behind_tls:
                    for raw in response.headers.get_list("set-cookie"):
                        name, _, value = raw.split(";", 1)[0].partition("=")
                        carried[name.strip()] = value.strip()

            def carry(request: httpx.Request, carried: dict[str, str] = carried) -> None:
                if carried and "cookie" not in request.headers:
                    request.headers["cookie"] = "; ".join(f"{k}={v}" for k, v in carried.items())

            with httpx.Client(
                base_url=base_url,
                headers=sent_headers,
                timeout=timeout,
                transport=transport,
                event_hooks={"request": [carry, note], "response": [answered]},
            ) as http:
                client = RecordingClient(http, per_thread[index], pacer, deadline)
                while time.monotonic() < deadline and not (0 < journeys_per_visitor <= done):
                    journey = scenario.choose(rng)
                    done += 1
                    try:
                        journey(client, memory)
                    except _Stop:
                        stopped = True
                        break
                    except (KeyError, TypeError, AttributeError):
                        continue  # a response that was not shaped as expected; the request itself is recorded
                    with lock:
                        journeys[journey.__name__] += 1
            # The API names a visitor by a cookie. A client that never sent one back (a `Secure` cookie
            # from an API reached over plain http stays in the jar) was a new visitor on every request:
            # no history, no click attributed to the slate it came from, no stable side in a canary.
            cookieless[index] += int(sent[0] > 0 and sent[1] == 0)
            # A pass that began as the run ended sent nothing: that is not a visitor the API saw.
            visitors[index] += int(sent[4] > 0)
            labelled[index] += int(sent[2] > 0)

    workers = [threading.Thread(target=visitor, args=(i,), name=f"loadtest-{i}") for i in range(threads)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    elapsed = time.monotonic() - started
    samples = [s for rows in per_thread for s in rows]
    return Result(
        samples,
        elapsed,
        threads,
        seconds,
        rps,
        base_url,
        agent,
        journeys,
        sum(visitors),
        sum(cookieless),
        sum(labelled),
    )


def _ms(seconds: float) -> float:
    return round(seconds * 1000.0, 2)


def summarise(result: Result) -> dict[str, Any]:
    """Requests per second, error rate and latency percentiles, overall and per endpoint. An error
    is a request that raised, or any response with a status of 400 or more."""
    by_name: dict[str, list[Sample]] = {}
    for s in result.samples:
        by_name.setdefault(s.name, []).append(s)

    def row(name: str, rows: list[Sample]) -> dict[str, Any]:
        times = [s.seconds for s in rows]
        errors = sum(s.status == 0 or s.status >= 400 for s in rows)
        return {
            "endpoint": name,
            "requests": len(rows),
            "errors": errors,
            "error_rate": errors / len(rows) if rows else 0.0,
            "p50_ms": _ms(percentile(times, 0.50)) if times else None,
            "p95_ms": _ms(percentile(times, 0.95)) if times else None,
            "p99_ms": _ms(percentile(times, 0.99)) if times else None,
            "max_ms": _ms(max(times)) if times else None,
        }

    total = row("all requests", result.samples)
    statuses = Counter(s.status for s in result.samples)
    return {
        "requests": len(result.samples),
        "elapsed_s": round(result.elapsed, 2),
        "rps": round(len(result.samples) / result.elapsed, 2) if result.elapsed > 0 else 0.0,
        "error_rate": total["error_rate"],
        "overall": total,
        "endpoints": [row(name, rows) for name, rows in sorted(by_name.items())],
        "statuses": {("no response" if k == 0 else str(k)): v for k, v in sorted(statuses.items())},
        "journeys": dict(sorted(result.journeys.items())),
        "threads": result.threads,
        "seconds": result.seconds,
        "rps_target": result.rps_target,
        "base_url": result.base_url,
        "user_agent": result.user_agent,
        "visitors": result.visitors,
        "cookieless_visitors": result.cookieless,
        "labelled_visitors": result.labelled,
    }


STORE = config.ARTIFACTS / "ops" / "loadtest"  # the last result of each tool, kept for the Lab page


def _number(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None  # Locust writes N/A where it has no value


def locust_summary(prefix: Path | str, note: str = "") -> dict[str, Any]:
    """Read what `locust --headless --csv PREFIX` wrote (PREFIX_stats.csv, PREFIX_stats_history.csv)
    into the shape of `summarise`. Locust reports percentiles rounded to its own buckets, so they are
    approximate; the request and failure counts are exact."""
    import csv

    prefix = Path(prefix)
    stats = prefix.with_name(prefix.name + "_stats.csv")
    if not stats.is_file():
        raise FileNotFoundError(f"{stats} does not exist: run locust with --headless --csv {prefix}")
    with stats.open(encoding="utf-8", newline="") as fh:
        table = list(csv.DictReader(fh))

    def row(r: dict[str, str]) -> dict[str, Any]:
        requests = int(_number(r["Request Count"]) or 0)
        errors = int(_number(r["Failure Count"]) or 0)
        return {
            "endpoint": r["Name"],
            "requests": requests,
            "errors": errors,
            "error_rate": errors / requests if requests else 0.0,
            "p50_ms": _number(r["50%"]),
            "p95_ms": _number(r["95%"]),
            "p99_ms": _number(r["99%"]),
            "max_ms": round(_number(r["Max Response Time"]) or 0.0, 2),
        }

    total = next((r for r in table if r["Name"] == "Aggregated"), None)
    if total is None:
        raise ValueError(f"{stats} has no Aggregated row")
    overall = {**row(total), "endpoint": "all requests"}
    users, elapsed = None, None
    history = prefix.with_name(prefix.name + "_stats_history.csv")
    if history.is_file():
        with history.open(encoding="utf-8", newline="") as fh:
            ticks = [r for r in csv.DictReader(fh) if r.get("Name") == "Aggregated"]
        stamps = [t for t in (_number(r["Timestamp"]) for r in ticks) if t is not None]
        counts = [int(u) for u in (_number(r["User Count"]) for r in ticks) if u is not None]
        users = max(counts) if counts else None
        elapsed = max(stamps) - min(stamps) if len(stamps) > 1 else None
    return {
        "tool": "locust",
        "requests": overall["requests"],
        "elapsed_s": round(elapsed, 1) if elapsed is not None else None,
        "rps": round(_number(total["Requests/s"]) or 0.0, 2),
        "error_rate": overall["error_rate"],
        "overall": overall,
        "endpoints": sorted(
            (row(r) for r in table if r["Name"] != "Aggregated"), key=lambda r: r["endpoint"]
        ),
        "users": users,
        "note": note,
        "source": stats.name,
    }


def remember(name: str, payload: dict[str, Any]) -> Path:
    """Keep the last result of one tool (`runner` or `locust`) so the page can show both."""
    import json

    STORE.mkdir(parents=True, exist_ok=True)
    path = STORE / f"{name}.json"
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return path


def remembered(name: str) -> dict[str, Any] | None:
    import json

    path = STORE / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _locust_section(locust: dict[str, Any], columns: list[dict[str, Any]]) -> dict[str, Any]:
    overall = locust["overall"]
    conditions = [
        ["Tool", "Locust, headless, from loadtest/locustfile.py (the same journeys and weights)"],
        ["Users", str(locust["users"]) if locust.get("users") is not None else "not recorded"],
        ["Duration", f"{locust['elapsed_s']:g} s" if locust.get("elapsed_s") is not None else "not recorded"],
        [
            "Pacing",
            "each user waits 0.5 to 2 seconds between journeys; the rate is what those users produced",
        ],
    ]
    if locust.get("note"):
        conditions.insert(0, ["Conditions", locust["note"]])
    return {
        "id": "locust",
        "title": "The same mix under Locust",
        "text": "Locust is the tool the plan names. It plays loadtest/scenario.py with its own users and its own "
        "clock, so its figures are a second measurement, not a copy of the one above. Its percentiles are "
        "rounded to Locust's reporting buckets.",
        "blocks": [
            {
                "type": "cards",
                "items": [
                    {"label": "Requests", "value": f"{locust['requests']:,}"},
                    {"label": "Requests per second", "value": f"{locust['rps']:g}"},
                    {"label": "Error rate", "value": f"{locust['error_rate']:.1%}"},
                    {"label": "p50", "value": f"{overall['p50_ms']:g} ms"},
                    {"label": "p95", "value": f"{overall['p95_ms']:g} ms"},
                    {"label": "p99", "value": f"{overall['p99_ms']:g} ms"},
                ],
            },
            {
                "type": "table",
                "title": "Per endpoint (Locust)",
                "columns": columns,
                "rows": locust["endpoints"],
            },
            {"type": "kv", "rows": conditions},
        ],
    }


def lab_document(
    summary: dict[str, Any] | None, note: str = "", locust: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The Lab document `loadtest` (docs/lab-documents.md). `note` states the conditions of the run
    in the operator's words (what else the machine was doing). `summary` is the result of this
    project's runner, `locust` the result of a Locust run (`locust_summary`); either may be absent,
    not both."""
    from reco.ops.labdoc import col, document

    if summary is None and locust is None:
        raise ValueError("nothing to report: neither a runner result nor a Locust result")
    columns = [
        col("endpoint", "Endpoint"),
        col("requests", "Requests", "integer"),
        col("error_rate", "Errors", "percent"),
        col("p50_ms", "p50 (ms)", "number"),
        col("p95_ms", "p95 (ms)", "number"),
        col("p99_ms", "p99 (ms)", "number"),
        col("max_ms", "Slowest (ms)", "number"),
    ]
    if summary is None:
        assert locust is not None
        text = (
            f"Locust: {locust['requests']:,} requests ({locust['rps']:g} a second), "
            f"{locust['error_rate']:.1%} errors."
        )
        return document(
            "loadtest",
            {
                "title": "Load test",
                "summary": text,
                "badges": [{"label": "Synthetic traffic", "tone": "warning"}],
                "sections": [_locust_section(locust, columns)],
            },
        )
    paced = summary["rps_target"] and summary["rps_target"] > 0
    pacing = (
        f"paced at {summary['rps_target']:g} requests a second in total"
        if paced
        else "not paced: each thread sent its next request as soon as the last one returned"
    )
    conditions = [
        ["Target", summary["base_url"]],
        ["Visitors (threads)", str(summary["threads"])],
        ["Duration", f"{summary['elapsed_s']:g} s (asked for {summary['seconds']:g} s)"],
        ["Pacing", pacing],
        [
            "User agent",
            f"{summary['user_agent']} (flagged as a crawler by the API, so nothing counts as a visitor)",
        ],
        ["Journeys completed", ", ".join(f"{k} {v}" for k, v in summary["journeys"].items()) or "none"],
        ["Responses by status", ", ".join(f"{k}: {v}" for k, v in summary["statuses"].items()) or "none"],
    ]
    if note:
        conditions.insert(0, ["Conditions", note])
    overall = summary["overall"]
    text = (
        f"{summary['requests']:,} requests in {summary['elapsed_s']:g} s ({summary['rps']:g} a second), "
        f"{summary['error_rate']:.1%} errors."
    )
    if note:
        text += f" {note[:1].upper() + note[1:]}."
    data = {
        "title": "Load test",
        "summary": text,
        "badges": [{"label": "Synthetic traffic", "tone": "warning"}],
        "sections": [
            {
                "id": "results",
                "title": "Results",
                "text": "Latency is measured at the client, so it includes the HTTP round trip on the loopback "
                "interface and the response's JSON. An error is a request that got no response or a status of 400 "
                "or more.",
                "blocks": [
                    {
                        "type": "cards",
                        "items": [
                            {"label": "Requests", "value": f"{summary['requests']:,}"},
                            {"label": "Requests per second", "value": f"{summary['rps']:g}"},
                            {"label": "Error rate", "value": f"{summary['error_rate']:.1%}"},
                            {"label": "p50", "value": f"{overall['p50_ms']} ms"},
                            {"label": "p95", "value": f"{overall['p95_ms']} ms"},
                            {"label": "p99", "value": f"{overall['p99_ms']} ms"},
                        ],
                    },
                    {
                        "type": "table",
                        "title": "Per endpoint",
                        "columns": columns,
                        "rows": summary["endpoints"],
                    },
                    {
                        "type": "note",
                        "tone": "warning",
                        "text": (
                            "The run was paced, so the requests per second above is the rate that was asked for, "
                            "not what the API can sustain. This is a latency measurement at light load. "
                            if paced
                            else "The run was not paced: the requests per second is what these threads could drive. "
                        )
                        + "A percentile over a few dozen requests is coarse: with fewer than 100 requests on an "
                        "endpoint its p99 is its slowest request.",
                    },
                ],
            },
            {
                "id": "conditions",
                "title": "How it was run",
                "text": "The mix is defined in loadtest/scenario.py: home page, department listing, product page "
                "with its two rails, add to cart with the rail shown afterwards, search, and the browser's event "
                "batches. loadtest/locustfile.py plays the same mix under Locust.",
                "blocks": [{"type": "kv", "rows": conditions}],
            },
        ],
    }
    if locust is not None:
        data["sections"].insert(1, _locust_section(locust, columns))
        data["summary"] += (
            f" Locust, separately: {locust['requests']:,} requests ({locust['rps']:g} a second), "
            f"{locust['error_rate']:.1%} errors."
        )
    return document("loadtest", data)
