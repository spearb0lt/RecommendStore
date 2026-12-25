"""The registry rules: which aliases a gateway applies, which it refuses, and the MLflow round trip."""

from __future__ import annotations

import dataclasses

import pytest

from reco.ops import registry as R
from reco.ops.rollout import Rollout, RolloutBook
from reco.serving.policy import SURFACES, PolicyBook, load_policies


@pytest.fixture(scope="module")
def book() -> PolicyBook:
    return load_policies()


def defaults_of(book: PolicyBook) -> dict[str, str]:
    return {s: book.default_for(s) for s in SURFACES}


def entry(
    book: PolicyBook, surface: str, alias: str, policy: str, version: int = 1, digest: str | None = None
):
    return R.Entry(surface, alias, version, policy, digest or book.get(policy).config_hash())


def test_config_hash_follows_everything_that_changes_what_is_served(book):
    base = book.get("for_you_mmr")
    assert base.config_hash() == dataclasses.replace(base, name="x", description="y").config_hash()
    for change in (
        {"params": {"mmr_lambda": 0.3}},  # two policies may differ in a re-ranker setting alone
        {"rerankers": ("preset",)},
        {"ranker": None},
        {"retrievers": base.retrievers[:-1]},
        {"fallback": "popular"},
    ):
        assert dataclasses.replace(base, **change).config_hash() != base.config_hash(), change
    assert len(base.config_hash()) == 16 and base.config()["params"] == {"mmr_lambda": 0.7}


def test_an_alias_cannot_bring_in_a_policy_the_profile_does_not_publish():
    """The live profile loads a short list of models. A champion or challenger alias naming a policy
    that needs another model would serve without it, so it is refused. The profile's own default
    may be such a policy (order_next keeps `next_item`): an alias that only repeats it is no change."""
    live = load_policies(profile="live")
    assert live.published is not None and "sasrec" not in live.published
    defaults = defaults_of(live)
    out = R.resolve(
        [
            entry(live, "home_for_you", R.CHAMPION, "for_you"),  # fourteen retrievers, most not published
            entry(live, "home_because_viewed", R.CHALLENGER, "sasrec"),
            entry(live, "pdp_similar", R.CHALLENGER, "rp3beta"),  # published: applies
            entry(live, "order_next", R.CHAMPION, defaults["order_next"]),
        ],
        live,
        defaults,
        RolloutBook(),
    )
    assert out.defaults == defaults  # the profile's own default (the compact pipeline) stays
    assert set(out.rollouts.rollouts) == {"pdp_similar"}
    states = {(row["surface"], row["alias"]): row["state"] for row in out.applied}
    assert states == {
        ("home_for_you", "champion"): "refused",
        ("home_because_viewed", "challenger"): "refused",
        ("pdp_similar", "challenger"): "applied",
        ("order_next", "champion"): "same",
    }
    assert set(live.get(defaults["order_next"]).models) - live.published  # it does need unpublished models
    assert len(out.problems) == 2 and all("does not publish" in p for p in out.problems)
    # without a profile nothing is withheld, so the same aliases apply
    full = load_policies()
    assert (
        R.resolve(
            [entry(full, "home_for_you", R.CHAMPION, "for_you_lite")], full, defaults_of(full), RolloutBook()
        ).problems
        == []
    )


def test_no_aliases_means_the_files_decide(book):
    files = RolloutBook({"pdp_similar": Rollout("pdp_similar", "rp3beta", "shadow")})
    out = R.resolve([], book, defaults_of(book), files)
    assert out.defaults == defaults_of(book) and out.rollouts.rollouts == files.rollouts
    assert out.applied == [] and out.problems == []


def test_champion_and_challenger_aliases_are_laid_over_the_files(book):
    defaults = defaults_of(book)
    files = RolloutBook(
        {"home_because_viewed": Rollout("home_because_viewed", "rp3beta", "canary", share=0.1, salt="s1")},
        queue_size=64,
    )
    out = R.resolve(
        [
            entry(book, "home_for_you", R.CHAMPION, "for_you_lite", 3),
            entry(book, "home_for_you", R.CHALLENGER, "for_you_mmr", 4),
            entry(book, "home_because_viewed", R.CHALLENGER, "itemknn", 2),
            entry(book, "home_trending", R.CHAMPION, defaults["home_trending"], 1),
        ],
        book,
        defaults,
        files,
    )
    assert out.problems == []
    assert out.defaults["home_for_you"] == "for_you_lite" and defaults["home_for_you"] != "for_you_lite"
    assert {k: v for k, v in out.defaults.items() if k != "home_for_you"} == {
        k: v for k, v in defaults.items() if k != "home_for_you"
    }
    # a challenger the rollout file does not mention runs as a shadow: shown to nobody
    assert out.rollouts.rollouts["home_for_you"] == Rollout("home_for_you", "for_you_mmr", "shadow")
    # one the file does mention keeps the file's exposure, with the registry's challenger
    canary = out.rollouts.rollouts["home_because_viewed"]
    assert (canary.challenger, canary.mode, canary.share, canary.salt) == ("itemknn", "canary", 0.1, "s1")
    assert out.rollouts.queue_size == 64
    states = {(r["surface"], r["alias"]): r["state"] for r in out.applied}
    assert states == {
        ("home_for_you", "champion"): "applied",
        ("home_trending", "champion"): "same",
        ("home_for_you", "challenger"): "applied",
        ("home_because_viewed", "challenger"): "applied",
    }
    assert files.rollouts["home_because_viewed"].challenger == "rp3beta"  # the input is not modified


def test_aliases_that_cannot_be_trusted_are_refused(book):
    defaults = defaults_of(book)
    out = R.resolve(
        [
            R.Entry("home_for_you", R.CHAMPION, 1, "deleted_policy", "0" * 16),
            entry(book, "home_trending", R.CHAMPION, "popular", 2, digest="f" * 16),  # an older configuration
            entry(book, "pdp_bundle", R.CHALLENGER, "rp3beta"),  # a bundle block has no rollout
            entry(book, "pdp_similar", R.CHALLENGER, defaults["pdp_similar"]),  # the champion itself
            R.Entry("no_such_surface", R.CHAMPION, 1, "popular", book.get("popular").config_hash()),
        ],
        book,
        defaults,
        RolloutBook(),
    )
    assert out.defaults == defaults and out.rollouts.rollouts == {}
    assert [r["state"] for r in out.applied] == ["refused", "refused", "ignored", "refused", "refused"]
    assert len(out.problems) == 4
    assert any("does not define" in p for p in out.problems)
    assert any("register the current configuration" in p for p in out.problems)


def test_a_promoted_champion_drops_the_file_rollout_that_names_it(book):
    defaults = defaults_of(book)
    files = RolloutBook({"pdp_similar": Rollout("pdp_similar", "rp3beta", "shadow")})
    out = R.resolve([entry(book, "pdp_similar", R.CHAMPION, "rp3beta")], book, defaults, files)
    assert out.defaults["pdp_similar"] == "rp3beta" and "pdp_similar" not in out.rollouts.rollouts
    assert any("now the champion" in p for p in out.problems)
    # with the rollout off in the file there is nothing to drop
    off = RolloutBook({"pdp_similar": Rollout("pdp_similar", "rp3beta", "off")})
    quiet = R.resolve([entry(book, "pdp_similar", R.CHAMPION, "rp3beta")], book, defaults, off)
    assert quiet.problems == [] and quiet.rollouts.rollouts["pdp_similar"].mode == "off"


def test_lab_document_names_who_decided(book):
    defaults = defaults_of(book)
    files = RolloutBook({"pdp_similar": Rollout("pdp_similar", "rp3beta", "shadow")})
    out = R.resolve([entry(book, "home_for_you", R.CHAMPION, "for_you_lite", 7)], book, defaults, files)
    doc = R.lab_document(out, defaults, files, {"home_for_you": [{"version": 7, "policy_id": "for_you_lite", "config_hash": "x", "aliases": ["champion"], "note": ""}]})  # fmt: skip
    assert doc["kind"] == "registry"
    rows = {r["surface"]: r for r in doc["data"]["sections"][0]["blocks"][0]["rows"]}
    assert (
        rows["home_for_you"]["champion"] == "for_you_lite"
        and rows["home_for_you"]["champion_from"] == "registry"
    )
    assert (
        rows["pdp_similar"]["challenger_from"] == "configs/rollout.yaml"
        and rows["pdp_similar"]["mode"] == "shadow"
    )
    assert rows["home_trending"]["champion_from"] == "configs/policies.yaml"
    assert [s["id"] for s in doc["data"]["sections"]] == ["surfaces", "aliases", "versions"]
    off = R.lab_document(R.resolve([], book, defaults, files), defaults, files, live={"enabled": False})
    assert "does not read the registry" in off["data"]["summary"]


# --------------------------------------------------------------------------------------
# against a real MLflow store (a scratch SQLite file)
# --------------------------------------------------------------------------------------


@pytest.fixture()
def registry(tmp_path, monkeypatch):
    pytest.importorskip("mlflow", reason="the registry needs MLflow (the train dependency group)")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    return R.Registry("sqlite:///" + (tmp_path / "registry.db").as_posix())


@pytest.mark.train
def test_register_alias_promote_round_trip(registry, book):
    seeded = R.seed_champions(registry, book, ["home_for_you", "pdp_similar"])
    assert [r["state"] for r in seeded] == ["champion set", "champion set"]
    again = R.seed_champions(registry, book, ["home_for_you", "pdp_similar"])
    assert [r["state"] for r in again] == ["unchanged", "unchanged"]
    assert [r["version"] for r in again] == [r["version"] for r in seeded]  # registering is idempotent

    version = registry.register("home_for_you", book.get("for_you_mmr"), note="more varied lists")
    assert version == 2 and registry.register("home_for_you", book.get("for_you_mmr")) == 2
    changed = dataclasses.replace(book.get("for_you_mmr"), params={"mmr_lambda": 0.4})
    assert registry.register("home_for_you", changed) == 3  # a new configuration is a new version
    registry.set_alias("home_for_you", R.CHALLENGER, version)

    entries = {(e.surface, e.alias): e for e in registry.entries()}
    assert entries[("home_for_you", R.CHAMPION)].policy_id == book.default_for("home_for_you")
    challenger = entries[("home_for_you", R.CHALLENGER)]
    assert (challenger.policy_id, challenger.version) == ("for_you_mmr", 2)
    assert challenger.config_hash == book.get("for_you_mmr").config_hash()

    out = R.resolve(registry.entries(), book, defaults_of(book), RolloutBook())
    assert out.problems == [] and out.rollouts.rollouts["home_for_you"].challenger == "for_you_mmr"

    new, old = registry.promote("home_for_you")
    assert (new.policy_id, new.alias, old.policy_id) == (
        "for_you_mmr",
        R.CHAMPION,
        book.default_for("home_for_you"),
    )
    after = {(e.surface, e.alias): e.policy_id for e in registry.entries()}
    assert after == {
        ("home_for_you", "champion"): "for_you_mmr",
        ("pdp_similar", "champion"): book.default_for("pdp_similar"),
    }
    promoted = R.resolve(registry.entries(), book, defaults_of(book), RolloutBook())
    assert promoted.defaults["home_for_you"] == "for_you_mmr"
    # seeding again never moves a champion somebody promoted
    assert "champion stays" in R.seed_champions(registry, book, ["home_for_you"])[0]["state"]

    history = registry.versions("home_for_you")
    assert [v["version"] for v in history] == [3, 2, 1]
    assert history[1]["aliases"] == ["champion"] and history[1]["note"] == "more varied lists"
    with pytest.raises(LookupError):
        registry.promote("home_for_you")  # no challenger left
    with pytest.raises(ValueError):
        registry.set_alias("home_for_you", "favourite", 1)
    with pytest.raises(KeyError):
        registry.register("no_such_surface", book.get("popular"))
