"""Rail fill: how often a policy cannot fill a surface by itself, and the promotion rule on it."""

from __future__ import annotations

import dataclasses
import json

import pytest
from typer.testing import CliRunner

from reco.ops import fill as f
from reco.ops import gate as g
from reco.serving.engine import Engine
from reco.serving.policy import PolicyBook, PolicySpec, RetrieverSpec, load_policies


@pytest.fixture
def histories(tiny_ds):
    hist = tiny_ds.histories(1)
    users = [u for u in range(tiny_ds.n_users) if len(hist.of(u))][:60]
    return [[int(i) for i in hist.of(u)[-50:]] for u in users]


@pytest.fixture
def engine(tiny_catalog, tiny_models):
    """The tiny engine with two more policies: one model and no fallback, and a model that is not
    saved in front of a fallback that is."""
    book = load_policies()
    bare = PolicySpec(
        id="bare", name="Bare", family="test", description="", retrievers=(RetrieverSpec(model="itemknn"),)
    )
    absent = PolicySpec(
        id="absent",
        name="Absent",
        family="test",
        description="",
        retrievers=(RetrieverSpec(model="no_such_model"),),
        fallback="category_popular",
    )
    policies = {**book.policies, bare.id: bare, absent.id: absent}
    return Engine(tiny_catalog, PolicyBook(policies, book.defaults), tiny_models)


def test_a_surface_seeded_by_the_page_is_asked_for_products_drawn_from_the_catalog(engine):
    result = f.measure(engine, "pdp_similar", "similar", requests=80, seed=3)
    assert result["requests"] == 80 and result["k"] == 12
    assert result["asked_with"] == "products drawn evenly from the catalog"
    assert result["config_hash"] == engine.book.get("similar").config_hash()
    assert 0.0 <= result["fewer"] <= result["short"] <= 1.0 and result["empty"] <= result["fewer"]
    assert result["short_requests"] == round(result["short"] * 80)
    again = f.measure(engine, "pdp_similar", "similar", requests=80, seed=3)
    assert again["short_requests"] == result["short_requests"]  # the same requests, the same count
    # more requests than products: every product once
    assert f.measure(engine, "pdp_similar", "similar", requests=10_000)["requests"] == engine.catalog.n_items


def test_a_surface_seeded_by_the_shopper_needs_histories(engine, histories):
    with pytest.raises(ValueError, match="sampled histories"):
        f.measure(engine, "home_for_you", "trending")
    result = f.measure(engine, "home_for_you", "trending", histories, requests=40)
    assert result["requests"] == 40 and result["asked_with"] == "sampled shopper histories"
    assert result["short"] == 0.0  # a best-seller list always has twelve items
    assert f.measure(engine, "home_for_you", "trending", histories, requests=500)["requests"] == len(
        histories
    )
    with pytest.raises(KeyError):
        f.measure(engine, "home_for_you", "no_such_policy", histories)


def test_short_counts_what_the_policy_could_not_supply_itself(engine):
    # a neighbour model restricted to one product type of four products cannot fill twelve places;
    # with no fallback the rail comes back with fewer, with one the fallback fills it
    bare = f.measure(engine, "pdp_similar", "bare", requests=120)
    full = f.measure(engine, "pdp_similar", "similar", requests=120)
    assert bare["short"] >= full["short"] and bare["fewer"] >= full["fewer"]
    # a policy whose model is not saved is answered by its fallback on every request
    absent = f.measure(engine, "pdp_similar", "absent", requests=50)
    assert absent["short"] == 1.0 and absent["missing_models"] == ["no_such_model"]


def _stored(tmp_path, engine, policy, short, **extra):
    spec = engine.book.get(policy)
    result = {
        "surface": "pdp_similar",
        "policy": policy,
        "config_hash": spec.config_hash(),
        "requests": 2000,
        "seed": 0,
        "short": short,
        "profile": "local",
        "dataset_version": "abc",
        "measured_at": "2027-01-01T10:00:00+00:00",
        **extra,
    }
    return f.store(result, tmp_path)


def test_the_rule_compares_the_challenger_with_the_champion(engine, tmp_path):
    book = engine.book
    champion, challenger = book.get("similar_blend"), book.get("rp3beta")
    kw = {"measured_dir": tmp_path, "dataset_version": "abc"}

    none = f.rule("pdp_similar", challenger, champion, **kw)
    assert none.state == g.NOT_CHECKED and "measure-fill --surface pdp_similar" in none.detail

    path = _stored(tmp_path, engine, "similar_blend", 0.01)
    assert path.parent.name == "fill" and path.name == "pdp_similar__similar_blend.json"
    assert f.rule("pdp_similar", challenger, champion, **kw).state == g.NOT_CHECKED  # one of two

    _stored(tmp_path, engine, "rp3beta", 0.70)
    failed = f.rule("pdp_similar", challenger, champion, **kw)
    assert failed.state == g.FAIL and failed.value == pytest.approx(0.69) and failed.threshold == 0.05
    assert "70.0%" in failed.detail and "1.0%" in failed.detail and "2,000" in failed.detail

    _stored(tmp_path, engine, "rp3beta", 0.06)
    assert f.rule("pdp_similar", challenger, champion, **kw).state == g.PASS  # exactly five points more
    _stored(tmp_path, engine, "rp3beta", 0.061)
    assert f.rule("pdp_similar", challenger, champion, **kw).state == g.FAIL
    _stored(tmp_path, engine, "rp3beta", 0.0)
    assert f.rule("pdp_similar", challenger, champion, **kw).state == g.PASS  # short less often

    loose = dataclasses.replace(g.GateConfig(), max_short_increase=None)
    assert f.rule("pdp_similar", challenger, champion, loose, **kw).state == g.NOT_CHECKED
    assert f.rule("pdp_similar", challenger, None, **kw).state == g.NOT_CHECKED


def test_a_stored_measurement_is_used_only_for_what_it_measured(engine, tmp_path):
    book = engine.book
    champion, challenger = book.get("similar_blend"), book.get("rp3beta")
    kw = {"measured_dir": tmp_path, "dataset_version": "abc"}
    _stored(tmp_path, engine, "similar_blend", 0.0)

    for extra, why in (
        ({"config_hash": "0000000000000000"}, "another configuration"),
        ({"profile": "live"}, "another deployment profile"),
        ({"dataset_version": "xyz"}, "another dataset version"),
        ({"requests": 500}, "not measured on the same requests"),
        ({"seed": 7}, "not measured on the same requests"),
        ({"short": None}, "is not measured"),
    ):
        _stored(tmp_path, engine, "rp3beta", **{"short": 0.0, **extra})
        verdict = f.rule("pdp_similar", challenger, champion, **kw)
        assert verdict.state == g.NOT_CHECKED and why in verdict.detail, why

    _stored(tmp_path, engine, "rp3beta", 0.0)
    assert f.rule("pdp_similar", challenger, champion, **kw).state == g.PASS
    # an unknown current dataset version does not invalidate anything
    assert f.rule("pdp_similar", challenger, champion, measured_dir=tmp_path).state == g.PASS
    (f.fill_dir(tmp_path) / "pdp_similar__rp3beta.json").write_text("{ not json", encoding="utf-8")
    assert f.rule("pdp_similar", challenger, champion, **kw).state == g.NOT_CHECKED


def test_the_threshold_is_read_from_the_gate_file():
    assert g.parse_config({}).max_short_increase == 0.05
    assert g.parse_config({"fill": {"max_short_increase": 0.2}}).max_short_increase == 0.2
    assert g.parse_config({"fill": {"max_short_increase": None}}).max_short_increase is None
    for bad in (
        {"fill": {"max_short_increase": 1.5}},
        {"fill": {"max_short_increase": -0.1}},
        {"fill": {"x": 1}},
    ):
        with pytest.raises(ValueError):
            g.parse_config(bad)
    assert g.load_config().max_short_increase == 0.05  # configs/gate.yaml


@pytest.fixture
def cli_store(engine, tiny_catalog, tiny_models, histories, tmp_path, monkeypatch):
    """Point the commands at the synthetic store and at an empty measurement folder."""
    import reco.serving.catalog as catalog_module
    import reco.serving.engine as engine_module
    from reco.ops import cli
    from reco.ops import measure as m

    monkeypatch.setattr(catalog_module.Catalog, "load", classmethod(lambda cls: tiny_catalog))
    monkeypatch.setattr(engine_module, "ModelStore", lambda *args, **kwargs: tiny_models)
    monkeypatch.setattr(m, "sample_histories", lambda n, seed=0, max_len=50, root=None: histories[:n])
    monkeypatch.setattr(g, "MEASURED_DIR", tmp_path / "gate")
    monkeypatch.setattr(g, "EVAL_DIR", tmp_path / "eval")
    monkeypatch.setattr(g, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(cli, "_deployed_book", lambda profile="": load_policies())
    monkeypatch.setattr(cli, "_profile_name", lambda: "local")
    monkeypatch.setattr(cli, "_dataset_version", lambda: "abc")
    return cli


def test_measure_fill_stores_the_champion_and_the_challenger(cli_store, tmp_path):
    runner = CliRunner()
    res = runner.invoke(cli_store.app, ["measure-fill", "--surface", "pdp_similar", "--requests", "60"])
    assert res.exit_code == 0, res.output
    folder = tmp_path / "gate" / "fill"
    # configs/rollout.yaml shadows rp3beta on this surface; the champion is the surface's default
    assert sorted(p.name for p in folder.glob("*.json")) == [
        "pdp_similar__rp3beta.json",
        "pdp_similar__similar_blend.json",
    ]
    stored = json.loads((folder / "pdp_similar__rp3beta.json").read_text(encoding="utf-8"))
    assert stored["requests"] == 60 and stored["profile"] == "local" and stored["dataset_version"] == "abc"
    assert "short of a full slate on" in res.output

    named = runner.invoke(
        cli_store.app,
        ["measure-fill", "--surface", "home_trending", "--policy", "trending", "--requests", "50"],
    )
    assert named.exit_code == 0 and (folder / "home_trending__trending.json").is_file()
    assert runner.invoke(cli_store.app, ["measure-fill", "--surface", "nowhere"]).exit_code != 0
    unknown = ["measure-fill", "--surface", "pdp_similar", "--policy", "no_such_policy"]
    assert runner.invoke(cli_store.app, unknown).exit_code != 0
    # a policy that needs a model which is not saved is refused, unless it is the surface's default
    withheld = runner.invoke(
        cli_store.app, ["measure-fill", "--surface", "pdp_similar", "--policy", "for_you"]
    )
    assert withheld.exit_code == 1 and "not saved" in withheld.output


def test_promote_reads_the_fill_of_the_challenger(cli_store, tmp_path):
    """The case that prompted the rule: every model of the challenger passes, and alone it leaves
    the rail short far more often than the champion."""
    runner = CliRunner()
    before = runner.invoke(cli_store.app, ["promote", "--surface", "pdp_similar"])
    assert "rp3beta on pdp_similar: INCOMPLETE" in before.output and "measure-fill" in before.output

    book = load_policies()
    for policy, short in (("similar_blend", 0.01), ("rp3beta", 0.70)):
        f.store(
            {
                "surface": "pdp_similar", "policy": policy, "config_hash": book.get(policy).config_hash(),
                "requests": 2000, "seed": 0, "short": short, "profile": "local", "dataset_version": "abc",
                "measured_at": "2027-01-01T10:00:00+00:00",
            },
            tmp_path / "gate",
        )  # fmt: skip
    failed = runner.invoke(cli_store.app, ["promote", "--surface", "pdp_similar"])
    assert failed.exit_code == 1, failed.output
    assert "rp3beta on pdp_similar: FAIL" in failed.output and "No edit is proposed" in failed.output
    assert "+  pdp_similar: rp3beta" not in failed.output
