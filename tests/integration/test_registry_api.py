"""The registry in the gateway: off by default; aliases applied on reload; a reload that cannot read
the registry changes nothing; the reload endpoint is for the operator only."""

from __future__ import annotations

from recoapi.services import registry as registry_service
from recoapi.services import rollout as rollout_service

from reco.ops import registry as R

TOKEN = {"x-reco-internal": "test-internal-token"}


class FakeRegistry:
    """Stands in for MLflow: a list of entries, and a switch to make it unreachable."""

    def __init__(self) -> None:
        self.rows: list[R.Entry] = []
        self.down = False

    def entries(self) -> list[R.Entry]:
        if self.down:
            raise ConnectionError("registry is away")
        return list(self.rows)

    def versions(self, surface: str) -> list[dict]:
        return [
            {"version": e.version, "policy_id": e.policy_id, "config_hash": e.config_hash, "aliases": [e.alias], "note": ""}
            for e in self.rows
            if e.surface == surface
        ]  # fmt: skip


def ok(resp, status: int = 200):
    assert resp.status_code == status, f"{resp.status_code}: {resp.text[:400]}"
    return resp.json()


def entry(api, surface: str, alias: str, policy: str, version: int = 1, digest: str | None = None) -> R.Entry:
    spec = api.app_state.engine.book.get(policy)
    return R.Entry(surface, alias, version, policy, digest or spec.config_hash())


def served_policy(api, surface: str) -> str:
    return ok(api.get("/v1/recommendations", params={"surface": surface, "k": 4}))["policy"]["id"]


def test_off_by_default_and_reload_needs_the_operator_token(api):
    assert ok(api.get("/v1/ops/registry")) == {
        "enabled": False,
        "state": "off",
        "detail": "RECO_REGISTRY_URI is not set",
    }
    assert api.post("/v1/ops/registry/reload").status_code == 403
    assert api.post("/v1/ops/registry/reload", headers={"x-reco-internal": "wrong"}).status_code == 403
    assert ok(api.post("/v1/ops/registry/reload", headers=TOKEN))["state"] == "off"
    doc = ok(api.get("/v1/lab/docs/registry"))
    assert doc["kind"] == "registry" and "does not read the registry" in doc["data"]["summary"]


def test_reload_applies_aliases_and_a_removed_alias_stops_applying(api):
    state = api.app_state
    fake = FakeRegistry()
    state.extras[registry_service.REGISTRY] = fake
    file_default = state.engine.book.default_for("home_trending")
    assert served_policy(api, "home_trending") == file_default == "trending"

    first = ok(api.post("/v1/ops/registry/reload", headers=TOKEN))
    assert first["state"] == "unchanged" and first["applied"] == []

    fake.rows = [
        entry(api, "home_trending", R.CHAMPION, "popular", 2),
        entry(api, "home_trending", R.CHALLENGER, "random", 3),
    ]
    applied = ok(api.post("/v1/ops/registry/reload", headers=TOKEN))
    assert applied["state"] == "applied" and applied["problems"] == []
    assert applied["defaults"]["home_trending"] == "popular"
    assert applied["challengers"]["home_trending"] == "random"
    assert served_policy(api, "home_trending") == "popular"  # the next request is served by the new champion
    shadow = rollout_service.book(state).on("home_trending")
    assert shadow is not None and (shadow.challenger, shadow.mode) == ("random", "shadow")
    assert ok(api.get("/v1/ops/registry"))["resolved_at"] == applied["resolved_at"]

    doc = ok(api.get("/v1/lab/docs/registry"))["data"]
    rows = {r["surface"]: r for r in doc["sections"][0]["blocks"][0]["rows"]}
    assert (
        rows["home_trending"]["champion"] == "popular"
        and rows["home_trending"]["champion_from"] == "registry"
    )
    assert rows["home_trending"]["file_default"] == "trending"
    assert any(b["label"].startswith("gateway: ") for b in doc["badges"])

    again = ok(api.post("/v1/ops/registry/reload", headers=TOKEN))
    assert again["state"] == "unchanged"  # the same aliases: nothing to swap

    fake.rows = []  # the operator removed both aliases: the files decide again
    back = ok(api.post("/v1/ops/registry/reload", headers=TOKEN))
    assert back["state"] == "applied" and back["defaults"]["home_trending"] == "trending"
    assert served_policy(api, "home_trending") == "trending"
    assert rollout_service.book(state).on("home_trending") is None


def test_a_registry_that_is_away_or_stale_changes_nothing(api):
    state = api.app_state
    fake = FakeRegistry()
    state.extras[registry_service.REGISTRY] = fake
    fake.rows = [entry(api, "home_trending", R.CHAMPION, "popular", 2)]
    assert ok(api.post("/v1/ops/registry/reload", headers=TOKEN))["defaults"]["home_trending"] == "popular"

    fake.down = True
    away = ok(api.post("/v1/ops/registry/reload", headers=TOKEN))
    assert away["state"] == "unavailable" and "ConnectionError" in away["detail"]
    assert away["defaults"]["home_trending"] == "popular"  # what was applied before is still reported
    assert served_policy(api, "home_trending") == "popular"  # and still served

    # the registry is back but points at an older configuration of the policy: refused, file default serves
    state.extras[registry_service.REGISTRY] = fake
    fake.down = False
    fake.rows = [entry(api, "home_trending", R.CHAMPION, "popular", 2, digest="0" * 16)]
    stale = ok(api.post("/v1/ops/registry/reload", headers=TOKEN))
    assert stale["defaults"]["home_trending"] == "trending" and len(stale["problems"]) == 1
    assert stale["applied"][0]["state"] == "refused"
    assert served_policy(api, "home_trending") == "trending"


def test_a_changed_challenger_starts_with_a_clean_rollback_window(api):
    from reco.ops.rollout import Rollout, RolloutBook

    state = api.app_state
    canary = Rollout("home_trending", "popular", "canary", share=0.5)
    state.extras[rollout_service.BOOK] = RolloutBook({"home_trending": canary})
    window = rollout_service.health(state, canary)
    for _ in range(60):
        window.record(True, 5.0)
    assert window.tripped is not None

    fake = FakeRegistry()
    state.extras[registry_service.REGISTRY] = fake
    fake.rows = [entry(api, "home_trending", R.CHALLENGER, "random", 4)]
    ok(api.post("/v1/ops/registry/reload", headers=TOKEN))
    moved = rollout_service.book(state).on("home_trending")
    assert moved is not None and (moved.challenger, moved.mode, moved.share) == ("random", "canary", 0.5)
    assert (
        rollout_service.health(state, moved).tripped is None
    )  # the old challenger's failures are not held against it


def test_a_run_can_bring_its_own_rollout_file(api, tmp_path):
    """RECO_ROLLOUT_FILE replaces configs/rollout.yaml; a path that is no file falls back to it."""
    state = api.app_state
    plan = tmp_path / "rollout.yaml"
    plan.write_text(
        "rollouts:\n  home_trending:\n    challenger: popular\n    mode: canary\n    share: 0.25\n",
        encoding="utf-8",
    )
    kept = state.extras.pop(rollout_service.BOOK)
    try:
        state.settings.reco_rollout_file = str(plan)
        found = rollout_service.book(state).on("home_trending")
        assert found is not None and (found.challenger, found.mode, found.share) == (
            "popular",
            "canary",
            0.25,
        )

        state.extras.pop(rollout_service.BOOK)
        state.settings.reco_rollout_file = str(tmp_path / "missing.yaml")
        shipped = rollout_service.book(state)  # configs/rollout.yaml as committed: no canary is on
        assert all(r.mode != "canary" for r in shipped.rollouts.values())
    finally:
        state.settings.reco_rollout_file = ""
        state.extras[rollout_service.BOOK] = kept
