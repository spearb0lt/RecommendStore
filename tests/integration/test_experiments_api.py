"""Experiments in the request path and in the Lab: assignment, exposure logging, interleaving, the
position swap, and the read-only API. Every test installs its own experiment book, so nothing here
depends on what configs/experiments.yaml is running."""

from __future__ import annotations

import json
import math

import pytest
from recoapi.models import Assignment, Impression
from recoapi.models import Experiment as ExperimentRow
from recoapi.services import experiments as service
from sqlalchemy import func, select

from reco.experiments import ILLUSTRATIVE_LABEL
from reco.experiments.assignment import assign
from reco.experiments.config import HOLDOUT, INTERLEAVED, parse_experiments
from reco.experiments.interleaving import NO_TEAM, TEAM_A, TEAM_B
from reco.explore.sampler import ExploreConfig, slate_log_prob


def ok(resp, status: int = 200):
    assert resp.status_code == status, f"{resp.status_code}: {resp.text[:400]}"
    return resp.json()


def click(api, item_id: int, request_id: str | None = None, position: int | None = None):
    body = {"events": [{"type": "click", "item_id": item_id, "request_id": request_id, "position": position}]}
    return ok(api.post("/v1/events", json=body), 202)


def install(api, doc: dict, strict: bool = True):
    """Give the running app this experiment book (what a restart with a new YAML file would do)."""
    state = api.app_state
    book = parse_experiments(doc, policies=set(state.engine.book.policies), strict=strict)
    state.extras[service.BOOK] = book
    state.extras.pop(service.SYNCED, None)
    return book


def new_visitor(api) -> str:
    api.cookies.clear()
    return ok(api.get("/v1/session"))["visitor_id"]


def trending_ab(**over) -> dict:
    exp = {
        "name": "Trending against popular",
        "surfaces": ["home_trending"],
        "status": "running",
        "salt": "t1",
        "primary_metric": "ctr",
        "guardrails": ["latency_ms", "fallback_rate"],
        "variants": [
            {"name": "control", "policy": "trending", "weight": 1},
            {"name": "treatment", "policy": "popular", "weight": 1},
        ],
    }
    return {"experiments": {"trend_test": exp | over}}


def rail(api, surface: str = "home_trending", **params):
    return ok(api.get("/v1/recommendations", params={"surface": surface, **params}))


# ------------------------------------------------------------------ assignment and exposure


def test_a_visitor_is_served_their_variant_and_the_exposure_is_logged_once(api, db):
    exp = install(api, trending_ab()).get("trend_test")
    seen = set()
    for _ in range(16):
        visitor = new_visitor(api)
        variant = assign(exp, visitor)
        first, second = rail(api), rail(api)
        assert first["policy"]["id"] == second["policy"]["id"] == exp.variant(variant).policy
        for res in (first, second):
            imp = db.get(Impression, res["request_id"])
            assert (imp.experiment_id, imp.variant) == ("trend_test", variant)
            assert all(0 < row["propensity"] <= 1 for row in imp.slate)  # still a logged stochastic draw
        rows = db.scalars(select(Assignment).where(Assignment.visitor_id == visitor)).all()
        assert [(r.experiment_id, r.variant, r.is_simulated) for r in rows] == [
            ("trend_test", variant, False)
        ]
        seen.add(variant)
    assert seen == {"control", "treatment"}
    # a surface outside the experiment is untouched
    click(api, 42)
    other = rail(api, "pdp_similar", item_id=42)
    assert db.get(Impression, other["request_id"]).experiment_id is None
    # the definition is mirrored into the table the exposure rows point at
    row = db.get(ExperimentRow, "trend_test")
    assert row.status == "running" and row.surface == "home_trending" and row.kind == "ab"
    assert row.started_at is not None and row.stopped_at is None
    assert [v["policy_id"] for v in row.variants] == ["trending", "popular"]


def test_the_exposure_row_keeps_a_visitor_in_their_variant(api, db):
    install(api, trending_ab())
    visitor = new_visitor(api)
    before = rail(api)["policy"]["id"]
    # the split is edited mid-flight: the hash would now send everyone to the treatment
    doc = trending_ab()
    doc["experiments"]["trend_test"]["variants"][0]["weight"] = 1e-9
    exp = install(api, doc).get("trend_test")
    assert assign(exp, visitor) == "treatment"
    assert rail(api)["policy"]["id"] == before
    assert db.scalar(select(func.count()).select_from(Assignment)) == 1
    # a stopped experiment enrols nobody, and its row is closed
    install(api, trending_ab(status="stopped"))
    new_visitor(api)
    res = rail(api)
    assert res["policy"]["id"] == "trending" and db.get(Impression, res["request_id"]).experiment_id is None
    assert db.scalar(select(func.count()).select_from(Assignment)) == 1
    ok(api.get("/v1/lab/experiments"))  # the Lab mirrors the new status
    db.expire_all()
    assert db.get(ExperimentRow, "trend_test").stopped_at is not None


def test_a_lab_override_wins_and_crawlers_are_never_enrolled(api, db):
    doc = trending_ab()
    doc["experiments"]["trend_test"]["variants"] = [
        {"name": "control", "policy": "popular"},
        {"name": "treatment", "policy": "popular"},
    ]
    install(api, doc)
    ok(api.put("/v1/lab/state", json={"enabled": True, "overrides": {"home_trending": "random"}}))
    res = rail(api)
    assert res["policy"]["id"] == "random"
    imp = db.get(Impression, res["request_id"])
    assert imp.experiment_id is None and imp.variant is None
    assert db.scalar(select(func.count()).select_from(Assignment)) == 0
    # the Lab's side-by-side comparison names its policies and logs nothing: no exposure either
    ok(
        api.get(
            "/v1/lab/compare",
            params={"surface": "home_trending", "policy_a": "trending", "policy_b": "popular"},
        )
    )
    assert db.scalar(select(func.count()).select_from(Assignment)) == 0
    # with the override gone the same visitor is enrolled
    ok(api.put("/v1/lab/state", json={"overrides": {}}))
    assert rail(api)["policy"]["id"] == "popular"
    assert db.scalar(select(func.count()).select_from(Assignment)) == 1
    # a crawler gets the surface default and no exposure row
    api.cookies.clear()
    bot = ok(
        api.get(
            "/v1/recommendations",
            params={"surface": "home_trending"},
            headers={"user-agent": "Googlebot/2.1"},
        )
    )
    assert bot["policy"]["id"] == "trending"
    assert db.scalar(select(func.count()).select_from(Assignment)) == 1


def test_held_out_visitors_get_the_default_and_are_counted_as_holdout(api, db):
    doc = trending_ab(holdout=0.5)
    doc["experiments"]["trend_test"]["variants"] = [
        {"name": "control", "policy": "popular"},
        {"name": "treatment", "policy": "random"},
    ]
    exp = install(api, doc).get("trend_test")
    seen = {}
    for _ in range(16):
        visitor = new_visitor(api)
        res = rail(api)
        variant = db.get(Impression, res["request_id"]).variant
        assert variant == assign(exp, visitor)
        expected = "trending" if variant == HOLDOUT else exp.variant(variant).policy
        assert res["policy"]["id"] == expected
        seen[variant] = seen.get(variant, 0) + 1
    assert HOLDOUT in seen and len(seen) >= 2
    listing = ok(api.get("/v1/lab/experiments"))["experiments"][0]
    arms = {a["variant"]: a for a in listing["arms"]}
    assert arms[HOLDOUT]["exposures"] == seen[HOLDOUT] and arms[HOLDOUT]["expected_share"] == 0.5
    assert arms[HOLDOUT]["policy"] is None and listing["exposures"] == 16
    assert arms["control"]["expected_share"] == arms["treatment"]["expected_share"] == 0.25


def test_an_experiment_on_a_listing_chooses_the_policy_that_orders_it(api, db):
    doc = {
        "experiments": {
            "listing_test": {
                "surfaces": ["listing_recommended"],
                "status": "running",
                "salt": "l1",
                "variants": [
                    {"name": "control", "policy": "popular"},
                    {"name": "treatment", "policy": "random"},
                ],
            }
        }
    }
    exp = install(api, doc).get("listing_test")
    visitor = new_visitor(api)
    variant = assign(exp, visitor)
    pages = [ok(api.get("/v1/items", params={"dept": "home", "page_size": 12, "page": p})) for p in (1, 2, 1)]
    assert {p["policy"]["id"] for p in pages} == {exp.variant(variant).policy}
    assert [i["id"] for i in pages[0]["items"]] == [
        i["id"] for i in pages[2]["items"]
    ]  # still stable per day
    for page in pages:
        imp = db.get(Impression, page["request_id"])
        assert (imp.experiment_id, imp.variant) == ("listing_test", variant)
        assert imp.position_randomized is False and "position_swap" not in imp.context_snapshot
    assert db.scalar(select(func.count()).select_from(Assignment)) == 1


# ------------------------------------------------------------------ interleaving


def interleave_doc() -> dict:
    return {
        "experiments": {
            "il_test": {
                "surfaces": ["pdp_similar"],
                "status": "running",
                "salt": "i1",
                "interleave": True,
                "variants": [{"name": "knn", "policy": "itemknn"}, {"name": "pop", "policy": "popular"}],
            }
        }
    }


def test_an_interleaved_rail_logs_teams_and_no_propensities(api, db):
    install(api, interleave_doc())
    click(api, 42)
    res = rail(api, "pdp_similar", item_id=42, k=6)
    assert res["policy"]["id"] == "interleave:il_test" and len(res["items"]) == 6
    imp = db.get(Impression, res["request_id"])
    assert (imp.experiment_id, imp.variant) == ("il_test", INTERLEAVED)
    assert imp.policy_id == "interleave:il_test" and imp.position_randomized is False
    # the list is not a draw from one policy, so no position carries a propensity
    assert all(row["sampled"] is False and row["propensity"] is None for row in imp.slate)
    il = imp.interleave_teams
    shown = [row["item"] for row in imp.slate]
    assert il["method"] == "team_draft" and len(il["teams"]) == len(shown) == len(set(shown))
    assert (il["a"]["variant"], il["a"]["policy_id"]) == ("knn", "itemknn")
    assert (il["b"]["variant"], il["b"]["policy_id"]) == ("pop", "popular")
    for item, team in zip(shown, il["teams"], strict=True):
        assert team in (TEAM_A, TEAM_B, NO_TEAM)
        if team != NO_TEAM:  # every drafted item comes from its own team's ranking
            assert item in il[team]["items"]
    assert abs(il["teams"].count(TEAM_A) - il["teams"].count(TEAM_B)) <= 1
    # both source slates keep their own propensities, so each can still be audited on its own
    for side in ("a", "b"):
        assert len(il[side]["items"]) == len(il[side]["propensities"])
        assert all(0 < p <= 1 for p in il[side]["propensities"])
    # a click is credited to the team that drafted the tile
    pos = il["teams"].index(TEAM_B)
    click(api, shown[pos], res["request_id"], pos)
    out = ok(api.get("/v1/lab/experiments/il_test"))
    assert out["kind"] == "interleave" and out["exposures"] == 1 and out["comparisons"] == []
    assert out["arms"] == [
        {"variant": INTERLEAVED, "policy": None, "expected_share": 1.0, "exposures": 1, "observed_share": 1.0}
    ]
    result = out["interleaving"]
    assert (result["wins_a"], result["wins_b"], result["ties"]) == (0, 1, 0)
    assert result["impressions"] == 1 and result["b"] == {"variant": "pop", "policy": "popular"}
    assert out["illustrative"] is True and out["caveat"] == ILLUSTRATIVE_LABEL


def test_interleaving_cannot_be_defined_where_the_order_is_fixed(api):
    doc = interleave_doc()
    doc["experiments"]["il_test"]["surfaces"] = ["listing_recommended"]
    with pytest.raises(ValueError, match="order there is fixed"):
        install(api, doc)
    book = install(api, doc, strict=False)  # the server's tolerant load drops it and says why
    assert book.experiments == {} and "il_test" in book.problems[0]
    assert ok(api.get("/v1/lab/experiments"))["problems"] == book.problems
    assert ok(api.get("/v1/items", params={"dept": "home"}))["request_id"]


# ------------------------------------------------------------------ position swap


def swap_doc(rate: float = 1.0) -> dict:
    return {"position_bias": {"enabled": True, "rate": rate, "top_k": 6, "surfaces": ["pdp_similar"]}}


def test_the_position_swap_is_logged_and_the_slate_stays_auditable(api, db):
    book = install(api, swap_doc())
    click(api, 42)
    swapped = kept = 0
    for anchor in range(30, 54):
        res = rail(api, "pdp_similar", item_id=anchor, k=6)
        imp = db.get(Impression, res["request_id"])
        record = imp.context_snapshot["position_swap"]
        assert imp.position_randomized is True and record["designated"] is True
        assert record["rate"] == 1.0 and record["swap_prob"] == 0.5 and record["n_pairs"] == 5
        i, j = record["pair"]
        assert j == i + 1 and 0 <= i < 5
        shown = [row["item"] for row in imp.slate]
        assert shown == [r["item"]["id"] for r in res["items"]]  # the log is what the visitor saw
        drawn = list(shown)
        moved = {row["position"]: row["drawn_position"] for row in imp.slate if "drawn_position" in row}
        if record["swapped"]:
            assert moved == {i: j, j: i}
            drawn[i], drawn[j] = drawn[j], drawn[i]
            swapped += 1
        else:
            assert moved == {}
            kept += 1
        # undo the swap and the slate's probability is recomputed from the log alone
        where = {item: n for n, item in enumerate(imp.candidates["ids"])}
        prop = {row["item"]: row["propensity"] for row in imp.slate}
        logp = slate_log_prob(
            imp.candidates["scores"], [where[item] for item in drawn], ExploreConfig(**imp.exploration)
        )
        assert logp == pytest.approx(sum(math.log(prop[item]) for item in drawn), rel=1e-6)
        expected = math.log(1.0) - math.log(5) + math.log(0.5)
        assert record["log_prob"] == pytest.approx(expected)
        # clicks on both positions of the pair, for the counts below
        click(api, shown[i], res["request_id"], i)
        if anchor % 2:
            click(api, shown[j], res["request_id"], j)
    assert swapped >= 3 and kept >= 3  # a fair coin over 24 impressions
    counts = service.swap_counts(db, "pdp_similar", n_pairs=5)
    assert counts.n.sum() == 24 and counts.n[:, 1].sum() == swapped
    assert counts.clicks_upper.sum() == 24 and counts.clicks_lower.sum() == 12
    assert service.swap_counts(db, "home_trending", n_pairs=5).n.sum() == 0
    curve = service.examination(db, book, "pdp_similar")
    assert curve.relative[0] == 1.0 and len(curve.relative) == 6 and curve.surface == "pdp_similar"
    listing = ok(api.get("/v1/lab/experiments"))["position_bias"]
    assert listing["enabled"] is True and listing["designated_impressions"] == {"pdp_similar": 24}


def test_the_position_swap_is_off_where_it_must_be(api, db):
    install(api, swap_doc())
    click(api, 42)
    # a surface that is not listed
    res = rail(api, "home_trending")
    imp = db.get(Impression, res["request_id"])
    assert imp.position_randomized is False and "position_swap" not in imp.context_snapshot
    # the Lab inspector shows the draw itself, and an explicit policy is a demonstration, not traffic
    ok(api.put("/v1/lab/state", json={"enabled": True, "inspector": True}))
    traced = rail(api, "pdp_similar", item_id=42, k=6)
    assert traced["items"][0]["trace"] is not None
    assert "position_swap" not in db.get(Impression, traced["request_id"]).context_snapshot
    ok(api.put("/v1/lab/state", json={"inspector": False, "overrides": {"pdp_similar": "popular"}}))
    chosen = rail(api, "pdp_similar", item_id=42, k=6)
    assert chosen["policy"]["id"] == "popular"
    assert db.get(Impression, chosen["request_id"]).position_randomized is False
    # where the order is fixed (bundles, listings) the definition itself is refused
    for surface in ("listing_recommended", "pdp_bundle"):
        with pytest.raises(ValueError, match="order there is fixed"):
            install(api, {"position_bias": {"enabled": True, "surfaces": [surface]}})


def test_a_rate_below_one_leaves_most_impressions_alone_but_always_logs_the_decision(api, db):
    install(api, swap_doc(rate=0.25))
    click(api, 42)
    designated = 0
    for anchor in range(20, 60):
        res = rail(api, "pdp_similar", item_id=anchor, k=6)
        imp = db.get(Impression, res["request_id"])
        record = imp.context_snapshot["position_swap"]
        assert imp.position_randomized is record["designated"]
        assert record["rate"] == 0.25
        if not record["designated"]:
            assert record["log_prob"] == pytest.approx(math.log(0.75)) and "pair" not in record
            assert not any("drawn_position" in row for row in imp.slate)
        designated += record["designated"]
    assert 2 <= designated <= 22  # Binomial(40, 0.25): mean 10


# ------------------------------------------------------------------ the Lab


def test_the_lab_lists_experiments_and_reports_results_as_illustrative(api, db, monkeypatch):
    # Fixed visitor ids, so the split is the same in every run (6 and 4 with this salt). With random
    # ids about one run in fifty puts at most one visitor in an arm, and that arm then has no ratio
    # metrics to assert on.
    ids = (f"{n:032x}" for n in range(1, 100))  # the shape of a real id: 32 hex digits
    monkeypatch.setattr("recoapi.security.new_visitor_id", lambda: next(ids))
    doc = trending_ab()
    doc["experiments"]["draft_one"] = {
        "surfaces": ["home_for_you"],
        "status": "draft",
        "salt": "d1",
        "holdout": 0.1,
        "variants": [{"name": "control", "policy": "for_you"}, {"name": "mmr", "policy": "for_you_mmr"}],
    }
    install(api, doc)
    variants = {}
    for n in range(10):
        visitor = new_visitor(api)
        res = rail(api)
        variants[visitor] = db.get(Impression, res["request_id"]).variant
        if n % 2 == 0:
            click(api, res["items"][0]["item"]["id"], res["request_id"], 0)
            click(api, res["items"][0]["item"]["id"], res["request_id"], 0)  # the same tile twice: one click
    listing = ok(api.get("/v1/lab/experiments"))
    assert listing["caveat"] == ILLUSTRATIVE_LABEL == "Illustrative only: far too little traffic"
    assert [e["id"] for e in listing["experiments"]] == ["trend_test", "draft_one"]
    live, draft = listing["experiments"]
    assert "salt" not in live and live["status"] == "running" and live["surfaces"] == ["home_trending"]
    assert live["exposures"] == 10 and live["started_at"] is not None
    assert {a["variant"]: a["exposures"] for a in live["arms"]} == {
        v: list(variants.values()).count(v) for v in ("control", "treatment")
    }
    assert [a["policy"] for a in live["arms"]] == ["trending", "popular"]
    assert min(a["exposures"] for a in live["arms"]) >= 2
    # ten visitors: the chi-square test needs an expected count of 5 per arm, which this just meets
    assert live["srm"]["checked"] is True and 0 <= live["srm"]["p_value"] <= 1
    assert live["srm"]["threshold"] == 0.0005
    assert draft["status"] == "draft" and draft["exposures"] == 0 and draft["started_at"] is None
    assert draft["srm"]["checked"] is False and draft["srm"]["mismatch"] is False
    assert [a["variant"] for a in draft["arms"]] == ["control", "mmr", HOLDOUT]

    out = ok(api.get("/v1/lab/experiments/trend_test"))
    assert out["illustrative"] is True and out["caveat"] == ILLUSTRATIVE_LABEL and out["units"] == 10
    assert out["interleaving"] is None and len(out["comparisons"]) == 1
    comp = out["comparisons"][0]
    assert (comp["control"], comp["treatment"]) == ("control", "treatment")
    assert comp["n_control"] + comp["n_treatment"] == 10
    metrics = {m["metric"]: m for m in comp["metrics"]}
    assert metrics["ctr"]["role"] == "primary" and comp["metrics"][0]["metric"] == "ctr"
    assert {m for m, row in metrics.items() if row["role"] == "guardrail"} == {"latency_ms", "fallback_rate"}
    # five visitors clicked once each (a repeated click on one tile counts once)
    clicks = metrics["clicks_per_user"]
    total = clicks["control"] * comp["n_control"] + clicks["treatment"] * comp["n_treatment"]
    assert total == pytest.approx(5.0)
    assert metrics["latency_ms"]["control"] > 0 and metrics["fallback_rate"]["control"] == 0.0
    ok(api.get("/v1/lab/experiments/no_such_experiment"), 404)
    # the same analysis as the service call the CLI uses
    direct = service.analysis_of(db, service.book(api.app_state).get("trend_test"))
    assert direct["units"] == 10 and direct["illustrative"] is True
    assert (
        service.analysis_of(db, service.book(api.app_state).get("trend_test"), simulated=True)["units"] == 0
    )


def test_the_lab_document_gets_a_live_section_and_survives_without_one(api, db):
    stored = {
        "kind": "experiments",
        "generated_at": "2026-12-25T00:00:00+00:00",
        "data": {
            "title": "Experimentation",
            "badges": [{"label": "Simulated data", "tone": "warning"}],
            "sections": [{"id": "overview", "title": "Overview", "blocks": []}],
        },
    }
    path = api.app_state.lab_dir / "experiments.json"
    path.write_text(json.dumps(stored), encoding="utf-8", newline="\n")
    # no experiment defined: the stored document is served as it is
    assert ok(api.get("/v1/lab/docs/experiments"))["data"] == stored["data"]
    install(api, trending_ab() | swap_doc(rate=0.5))
    for _ in range(6):
        new_visitor(api)
        res = rail(api)
        click(api, res["items"][1]["item"]["id"], res["request_id"], 1)
    doc = ok(api.get("/v1/lab/docs/experiments"))["data"]
    assert doc["badges"] == stored["data"]["badges"] and [s["id"] for s in doc["sections"]] == [
        "overview",
        "live",
    ]
    live = doc["sections"][1]
    assert "illustrative only" in live["title"]
    note, table = live["blocks"][0], live["blocks"][1]
    assert (
        note["type"] == "note" and note["tone"] == "warning" and note["text"].startswith(ILLUSTRATIVE_LABEL)
    )
    assert table["type"] == "table" and [r["id"] for r in table["rows"]] == ["trend_test"]
    keys = {c["key"] for c in table["columns"]}
    assert all(set(r) == keys for r in table["rows"])
    titles = [b.get("title", "") for b in live["blocks"]]
    assert any(t.startswith("trend_test: treatment against control") for t in titles)
    assert "Position-swap intervention (live)" in titles
    metric_table = next(b for b in live["blocks"] if b.get("title", "").startswith("trend_test: treatment"))
    assert all(set(r) == {c["key"] for c in metric_table["columns"]} for r in metric_table["rows"])
    json.dumps(doc, allow_nan=False)  # nothing in it that JSON cannot carry
    # the stored file is never rewritten by a read
    assert json.loads(path.read_text(encoding="utf-8")) == stored


def test_the_cli_prints_arms_too_small_for_an_interval(api, db, monkeypatch):
    """Three visitors: whatever the split, an arm has at most one, so differences come without an
    interval or a p-value (or do not exist). The command prints n/a; it used to stop with a
    TypeError on the first missing number."""
    from types import SimpleNamespace

    from typer.testing import CliRunner

    from reco.experiments import cli

    book = install(api, trending_ab())
    for _ in range(3):
        new_visitor(api)
        res = rail(api)
        click(api, res["items"][0]["item"]["id"], res["request_id"], 0)
    monkeypatch.setattr(cli, "_book", lambda strict=True: book)
    monkeypatch.setattr(cli, "_session", lambda: (SimpleNamespace(dispose=lambda: None), api.factory))
    res = CliRunner().invoke(cli.app, ["analyze", "trend_test"])
    assert res.exit_code == 0, res.output
    assert "3 visitors" in res.output and "treatment against control" in res.output
    assert "n/a" in res.output or "not enough data" in res.output
    assert cli._num(None, ".3f") == "n/a" and cli._num(0.25, "+.4f") == "+0.2500"


def test_the_cli_reads_the_same_event_log(api, db, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from typer.testing import CliRunner

    from reco.experiments import cli

    book = install(
        api, trending_ab() | {"position_bias": swap_doc()["position_bias"] | {"surfaces": ["home_trending"]}}
    )
    for n in range(8):
        new_visitor(api)
        res = rail(api)
        click(api, res["items"][n % 2]["item"]["id"], res["request_id"], n % 2)
    # the CLI opens its own connection to the configured database; here it gets the test database
    monkeypatch.setattr(cli, "_book", lambda strict=True: book)
    monkeypatch.setattr(cli, "_session", lambda: (SimpleNamespace(dispose=lambda: None), api.factory))
    runner = CliRunner()
    res = runner.invoke(cli.app, ["analyze", "trend_test"])
    assert res.exit_code == 0, res.output
    assert "8 visitors" in res.output and ILLUSTRATIVE_LABEL in res.output
    assert "treatment against control" in res.output and "sample-ratio check" in res.output
    res = runner.invoke(cli.app, ["analyze", "trend_test", "--json"])
    assert res.exit_code == 0 and json.loads(res.output)["units"] == 8
    assert runner.invoke(cli.app, ["analyze", "no_such_experiment"]).exit_code != 0
    out = tmp_path / "curve.json"
    res = runner.invoke(cli.app, ["position-bias", "--surface", "home_trending", "--out", str(out)])
    assert res.exit_code == 0, res.output
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["surface"] == "home_trending" and saved["relative"][0] == 1.0
    assert sum(saved["n_designated"]) == 8
