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


def run(
    base_url: str,
    threads: int = 4,
    seconds: float = 30.0,
    rps: float = 8.0,
    seed: int = 0,
    transport: httpx.BaseTransport | None = None,
    scenario: ModuleType | None = None,
    timeout: float = 15.0,
) -> Result:
    """Drive the scenario against `base_url` for `seconds` with `threads` visitors. `transport`
    lets a test answer the requests in-process."""
    scenario = scenario or load_scenario()
    pacer = Pacer(rps)
    started = time.monotonic()
    deadline = started + seconds
    per_thread: list[list[Sample]] = [[] for _ in range(threads)]
    journeys: Counter = Counter()
    lock = threading.Lock()

    def visitor(index: int) -> None:
        rng = random.Random(seed * 1000 + index)
        memory = scenario.Memory(rng)
        headers = {"user-agent": scenario.USER_AGENT}
        with httpx.Client(base_url=base_url, headers=headers, timeout=timeout, transport=transport) as http:
            client = RecordingClient(http, per_thread[index], pacer, deadline)
            while time.monotonic() < deadline:
                journey = scenario.choose(rng)
                try:
                    journey(client, memory)
                except _Stop:
                    break
                except (KeyError, TypeError, AttributeError):
                    continue  # a response that was not shaped as expected; the request itself is recorded
                with lock:
                    journeys[journey.__name__] += 1

    workers = [threading.Thread(target=visitor, args=(i,), name=f"loadtest-{i}") for i in range(threads)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    elapsed = time.monotonic() - started
    samples = [s for rows in per_thread for s in rows]
    return Result(samples, elapsed, threads, seconds, rps, base_url, scenario.USER_AGENT, journeys)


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
    }


def lab_document(summary: dict[str, Any], note: str = "") -> dict[str, Any]:
    """The Lab document `loadtest` (docs/lab-documents.md). `note` states the conditions of the run
    in the operator's words (what else the machine was doing)."""
    from reco.ops.labdoc import col, document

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
    columns = [
        col("endpoint", "Endpoint"),
        col("requests", "Requests", "integer"),
        col("error_rate", "Errors", "percent"),
        col("p50_ms", "p50 (ms)", "number"),
        col("p95_ms", "p95 (ms)", "number"),
        col("p99_ms", "p99 (ms)", "number"),
        col("max_ms", "Slowest (ms)", "number"),
    ]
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
    return document("loadtest", data)
