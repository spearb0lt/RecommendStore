"""The whole-policy serving measurement: it times the policy that was asked for, in the real engine."""

from __future__ import annotations

import json

import pytest

from reco.ops import measure as m


@pytest.fixture
def small_store(tiny_catalog, tiny_models, tiny_ds, monkeypatch):
    """Point the measurement at the synthetic catalog, models and histories."""
    import reco.serving.catalog as catalog_module
    import reco.serving.engine as engine_module

    monkeypatch.setattr(catalog_module.Catalog, "load", classmethod(lambda cls: tiny_catalog))
    monkeypatch.setattr(engine_module, "ModelStore", lambda *args, **kwargs: tiny_models)
    hist = tiny_ds.histories(1)

    def sample(n, seed=0, max_len=50, root=None):
        users = [u for u in range(tiny_ds.n_users) if len(hist.of(u))][:n]
        return [[int(i) for i in hist.of(u)[-max_len:]] for u in users]

    monkeypatch.setattr(m, "sample_histories", sample)


def test_measure_policy_times_the_named_pipeline(small_store, tmp_path):
    result = m.measure_policy("similar", requests=40, warmup=5, k=8)
    assert result["policy"] == "similar"
    assert result["models"] == ["itemknn", "rp3beta"]
    assert result["requests"] == 40 and result["k"] == 8
    assert result["served_by_model"] > 30  # the policy itself answered, not its fallback
    assert 0 < result["serving_p50_ms"] <= result["serving_p95_ms"] <= result["serving_p99_ms"]
    assert result["resident_mb"] is None or result["resident_mb"] > 10

    path = m.store(result, tmp_path)
    assert path.name == "policy_similar.json"  # cannot collide with a model's own measurement
    assert json.loads(path.read_text(encoding="utf-8"))["serving_p95_ms"] == result["serving_p95_ms"]


def test_measure_policy_refuses_what_it_cannot_time(small_store):
    with pytest.raises(KeyError, match="no_such_policy"):
        m.measure_policy("no_such_policy")
    with pytest.raises(FileNotFoundError, match="als"):
        m.measure_policy("als", requests=20)  # the artifact is not in the synthetic store


def test_one_model_measurement_keeps_its_file_name(tmp_path):
    path = m.store({"model": "rp3beta", "serving_p95_ms": 8.0}, tmp_path)
    assert path.name == "rp3beta.json"


def test_measure_profile_serves_every_surface_with_its_default(small_store, tmp_path):
    from reco.serving.policy import SURFACES, load_policies

    result = m.measure_profile("local", requests=8, warmup=2)
    book = load_policies(profile="local")
    assert set(result["surfaces"]) == set(SURFACES)
    assert result["requests_per_surface"] == 8
    for surface, row in result["surfaces"].items():
        assert row["default_policy"] == book.default_for(surface)
        assert sum(row["served_by"].values()) == 8
        assert 0 <= row["serving_p50_ms"] <= row["serving_p95_ms"] <= result["slowest_p95_ms"]
    assert result["default_policies"] == sorted({book.default_for(s) for s in SURFACES})
    assert {"rp3beta", "itemknn", "trending"} <= set(result["models_loaded"])
    assert m.store(result, tmp_path).name == "profile_local.json"
