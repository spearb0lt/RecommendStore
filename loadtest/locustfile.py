"""Locust load test for the RecommendStore API.

    uvx locust -f loadtest/locustfile.py --host http://127.0.0.1:8000

UNVERIFIED: Locust is not a dependency of this project and was not installed on the machine this
file was written on, so it has never been run. What is checked (tests/unit/test_ops_loadtest.py):
the file parses, and it takes its journeys and their weights from scenario.py, which the
dependency-free runner `reco ops loadtest` does run.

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
