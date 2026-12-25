"""The serving pack (reco/serving/pack.py): exactly the files a deployment profile's API reads."""

from __future__ import annotations

import dataclasses
import json

import pytest

from reco.serving import pack
from reco.serving.catalog import Catalog
from reco.serving.engine import Engine, ModelStore, RecContext
from reco.serving.policy import load_policies


@pytest.fixture()
def project(tiny_frames, tiny_models, tmp_path):
    """A project root in miniature: processed data with more in it than the API reads, the fitted
    models, personas, Lab documents, and things that must never be packed."""
    items, cats = tiny_frames
    data, artifacts = tmp_path / "data", tmp_path / "artifacts"
    processed = data / "processed"
    processed.mkdir(parents=True)
    items.write_parquet(processed / "items.parquet")
    cats.write_parquet(processed / "categories.parquet")
    (processed / "manifest.json").write_text(json.dumps({"dataset_version": "synthetic"}), encoding="utf-8")
    for private in ("interactions.parquet", "users.parquet", "reviews.parquet"):
        (processed / private).write_bytes(b"people")
    for name, model in tiny_models.loaded().items():  # the fixture keeps them in memory: save as a run does
        model.save(artifacts / "models" / name)
    (artifacts / "serving").mkdir()
    (artifacts / "serving" / "personas.json").write_text('{"personas": []}', encoding="utf-8")
    (artifacts / "lab").mkdir()
    (artifacts / "lab" / "leaderboard.json").write_text("{}", encoding="utf-8")
    (artifacts / "lab" / "notes.txt").write_text("not a document", encoding="utf-8")
    (artifacts / "logs").mkdir()
    (artifacts / "logs" / "train.log").write_text("log", encoding="utf-8")
    (artifacts / "loop").mkdir()
    (artifacts / "loop" / "internal_token").write_text("secret", encoding="utf-8")
    return data, artifacts


def small_book(models):
    """The shipped policies under a profile that publishes only these models."""
    return dataclasses.replace(load_policies(), published=frozenset(models))


def test_a_pack_holds_the_catalog_the_published_models_and_nothing_private(project, tmp_path):
    data, artifacts = project
    out = tmp_path / "pack"
    manifest = pack.build(
        out, data=data, artifacts=artifacts, book=small_book(["popular", "trending", "itemknn"])
    )
    paths = {f["path"] for f in manifest["files"]}
    assert {f"data/processed/{n}" for n in pack.CATALOG_FILES} <= paths
    assert manifest["models"] == ["itemknn", "popular", "trending"] and manifest["missing_models"] == []
    assert "artifacts/serving/personas.json" in paths and "artifacts/lab/leaderboard.json" in paths
    # nothing about people, no other model, no log, no token, no stray file
    on_disk = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    assert on_disk == paths | {pack.MANIFEST}
    for forbidden in (
        "interactions",
        "users.parquet",
        "reviews",
        "rp3beta",
        "ease",
        "logs",
        "loop",
        "notes.txt",
    ):
        assert not any(forbidden in p for p in on_disk), forbidden
    assert manifest["dataset_version"] == "synthetic"
    assert manifest["bytes"] == sum((out / p).stat().st_size for p in paths) > 0
    assert pack.verify(out) == []


def test_an_api_can_serve_from_a_pack_alone(project, tmp_path):
    """The point of the pack: a catalog and an engine built from its directory, and nothing else,
    serve the profile's policies."""
    data, artifacts = project
    out = tmp_path / "pack"
    book = small_book(["popular", "trending", "itemknn", "rp3beta"])
    pack.build(out, data=data, artifacts=artifacts, book=book)
    catalog = Catalog.load(out / "data" / "processed")
    engine = Engine(catalog, book, ModelStore(root=out / "artifacts" / "models", only=book.published))
    ctx = RecContext(surface="pdp_similar", anchor_item=3, history=[3], k=5, policy_id="similar", seed=1)
    slate = engine.recommend(ctx)
    assert len(slate.items) == 5 and slate.policy.id == "similar" and not engine.missing_models("similar")
    # a model the profile withholds is absent for this engine even though the test's disk has it
    assert not (out / "artifacts" / "models" / "ease").exists() and engine.missing_models("ease") == ["ease"]


def test_a_model_that_is_not_on_the_disk_is_reported_not_invented(project, tmp_path):
    data, artifacts = project
    manifest = pack.build(
        tmp_path / "pack", data=data, artifacts=artifacts, book=small_book(["popular", "sasrec"])
    )
    assert manifest["models"] == ["popular"] and manifest["missing_models"] == ["sasrec"]
    # without a profile list, every model some policy names is wanted
    full = load_policies()
    assert full.published is None
    assert set(pack.models_of(full)) == {m for p in full.policies.values() for m in p.models}
    assert {"sasrec", "ltr", "popular"} <= set(pack.models_of(full))


def test_the_catalog_is_required_and_a_foreign_directory_is_never_replaced(project, tmp_path):
    data, artifacts = project
    book = small_book(["popular"])
    precious = tmp_path / "thesis"
    precious.mkdir()
    (precious / "chapter1.txt").write_text("years of work", encoding="utf-8")
    with pytest.raises(FileExistsError, match="not a serving pack"):
        pack.build(precious, data=data, artifacts=artifacts, book=book)
    assert (precious / "chapter1.txt").read_text(encoding="utf-8") == "years of work"
    # an empty directory and an earlier pack are fine to write into
    out = tmp_path / "pack"
    out.mkdir()
    pack.build(out, data=data, artifacts=artifacts, book=book)
    (out / "stale.bin").write_bytes(b"x")
    pack.build(out, data=data, artifacts=artifacts, book=book)
    assert not (out / "stale.bin").exists()
    (data / "processed" / "items.parquet").unlink()
    with pytest.raises(FileNotFoundError, match=r"items\.parquet"):
        pack.build(tmp_path / "other", data=data, artifacts=artifacts, book=book)
    assert not (tmp_path / "other").exists()  # nothing half-written is left behind


def test_verify_finds_what_changed_went_missing_or_was_added(project, tmp_path):
    data, artifacts = project
    out = tmp_path / "pack"
    pack.build(out, data=data, artifacts=artifacts, book=small_book(["popular", "itemknn"]))
    assert pack.verify(out) == []
    victim = next(p for p in (out / "artifacts" / "models" / "itemknn").rglob("*") if p.is_file())
    victim.write_bytes(victim.read_bytes() + b"!")
    (out / "data" / "processed" / "categories.parquet").unlink()
    (out / "artifacts" / "extra.npy").write_bytes(b"added")
    problems = pack.verify(out)
    assert sorted(p.split(":")[0] for p in problems) == ["changed", "missing", "not in the manifest"]
    assert pack.verify(tmp_path) == [f"no {pack.MANIFEST}: not a serving pack"]


def test_the_shipped_live_profile_packs_only_its_published_models():
    live = load_policies(profile="live")
    assert pack.models_of(live) == sorted(live.published)
    assert not set(pack.models_of(live)) & {"sasrec", "twotower", "gru4rec", "text_emb", "multvae"}
