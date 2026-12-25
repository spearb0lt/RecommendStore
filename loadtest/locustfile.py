"""Locust load test for the RecommendStore API.

    uv run --no-sync locust -f loadtest/locustfile.py --host http://127.0.0.1:8000 \
        --headless -u 20 -t 90s --csv artifacts/ops/locust/run
    reco ops locust-report --csv-prefix artifacts/ops/locust/run     # adds the result to the Lab page

Locust is in the `mlops` dependency group (2.48.0). Run on 2026-12-26 with 20 users for 90 seconds:
2,913 requests, no failure (docs/mlops.md, section 5). The journeys and their weights come from
scenario.py, which the dependency-free runner `reco ops loadtest` plays as well; a test checks
that this file takes its mix from there (tests/unit/test_ops_loadtest.py).

The API limits each client address to RATE_LIMIT_PER_MINUTE requests a minute (600 by default).
A load test from one machine exceeds that at once and then measures 429 responses. Start the API
under test with a higher limit, for example RATE_LIMIT_PER_MINUTE=1000000.
"""

from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # scenario.py sits next to this file

import scenario
from locust import HttpUser, between


class LocustClient:
    """Adapts Locust's HTTP session to the client the journeys expect. `name` groups the statistics
    by route template instead of by URL."""

    def __init__(self, session) -> None:
        self.session = session

    @staticmethod
    def _body(response):
        if not response.ok:
            return None
        try:
            return response.json()
        except ValueError:
            return None

    def get(self, name, path, params=None):
        return self._body(self.session.get(path, params=params, name=name))

    def post(self, name, path, json):
        return self._body(self.session.post(path, json=json, name=name))

    def delete(self, name, path):
        return self._body(self.session.delete(path, name=name))


def _task(journey):
    def run(user):
        journey(user.api, user.memory)

    run.__name__ = journey.__name__
    return run


class StoreVisitor(HttpUser):
    wait_time = between(0.5, 2.0)
    tasks = {_task(journey): weight for journey, weight in scenario.JOURNEYS}

    def on_start(self) -> None:
        self.client.headers["User-Agent"] = scenario.USER_AGENT
        self.api = LocustClient(self.client)
        self.memory = scenario.Memory(random.Random())
