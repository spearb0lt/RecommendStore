"""Drift measures on SIMULATED samples: planted shifts must be found, and two samples of the same
distribution must not raise an alarm. Also the DuckDB reader on a tiny dataset built in a temp dir."""

from __future__ import annotations

import json

import numpy as np
import pytest

from reco.ops import drift as d
from reco.ops.drift import MODERATE, SHIFT, STABLE, DriftConfig, NativeBackend

CFG = DriftConfig()
PERIODS = ("train", "test")


def test_psi_by_hand_and_at_the_edges():
    ref = np.array([1.0] * 50 + [2.0] * 50)
    cur = np.array([1.0] * 80 + [2.0] * 20)
    # two bins: shares 0.5 / 0.5 against 0.8 / 0.2
    expected = (0.8 - 0.5) * np.log(0.8 / 0.5) + (0.2 - 0.5) * np.log(0.2 / 0.5)
    assert d.psi(ref, cur) == pytest.approx(expected)
    assert d.psi(ref, ref) == 0.0
    assert d.psi(ref, cur) == pytest.approx(d.psi(cur, ref), rel=0.5)  # symmetric in form, bins differ
    assert np.isnan(d.psi(np.array([]), cur)) and np.isnan(d.psi(ref, np.array([])))
    # a bin the current sample never visits is floored, not infinite
    assert np.isfinite(d.psi(np.arange(1000.0), np.full(1000, 5.0)))
    rng = np.random.default_rng(0)
    same = d.psi(rng.normal(size=20_000), rng.normal(size=20_000))
    moved = d.psi(rng.normal(size=20_000), rng.normal(loc=1.0, size=20_000))
    assert same < 0.01 and moved > 0.25


def test_ks_statistic():
    stat, p = d.ks(np.arange(100.0), np.arange(100.0) + 1000.0)  # disjoint samples
    assert stat == 1.0 and p < 1e-10
    stat, p = d.ks(np.arange(100.0), np.arange(100.0))
    assert stat == 0.0 and p == pytest.approx(1.0)
    # by hand: {1,2,3,4} against {3,4,5,6}; the curves are furthest apart on [2, 3): 0.5 against 0
    stat, _ = d.ks(np.array([1.0, 2.0, 3.0, 4.0]), np.array([3.0, 4.0, 5.0, 6.0]))
    assert stat == pytest.approx(0.5)


def test_categorical_distance():
    out = d.categorical({"a": 50, "b": 50}, {"a": 80, "b": 20})
    assert out["tv"] == pytest.approx(0.3) and out["dof"] == 1.0 and out["p_value"] < 1e-4
    # chi-square of the 2 x 2 table by hand: expected 65 / 35 in each row
    assert out["chi2"] == pytest.approx(2 * (15**2 / 65 + 15**2 / 35))
    assert d.categorical({"a": 10, "b": 30}, {"a": 100, "b": 300})["tv"] == pytest.approx(0.0)
    assert d.categorical({"a": 10}, {"b": 10})["tv"] == pytest.approx(1.0)  # a category only one side has
    assert np.isnan(d.categorical({"a": 10}, {"a": 5})["tv"])  # one category: nothing to compare
    assert np.isnan(d.categorical({}, {"a": 5, "b": 1})["tv"])
    assert d.counts_of(["x", "y", "x"]) == {"x": 2.0, "y": 1.0}


def test_cosine_distance_and_auc():
    assert d.cosine_distance([1, 0], [1, 0]) == pytest.approx(0.0)
    assert d.cosine_distance([1, 0], [0, 1]) == pytest.approx(1.0)
    assert d.cosine_distance([1, 0], [-2, 0]) == pytest.approx(2.0)
    assert np.isnan(d.cosine_distance([0, 0], [1, 0]))
    labels = np.array([0, 0, 1, 1], dtype=bool)
    assert d.auc(np.array([0.1, 0.2, 0.8, 0.9]), labels) == 1.0
    assert d.auc(np.array([0.9, 0.8, 0.2, 0.1]), labels) == 0.0
    assert d.auc(np.array([0.5, 0.5, 0.5, 0.5]), labels) == 0.5  # ties share their rank
    assert d.auc(np.array([0.1, 0.8, 0.2, 0.9]), labels) == 0.75  # one of four pairs is the wrong way round
    assert np.isnan(d.auc(np.array([0.1, 0.2]), np.array([True, True])))


def test_domain_classifier_tells_a_planted_shift_from_none():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(3000, 16)), rng.normal(size=(3000, 16))
    assert abs(d.domain_auc(a, b, seed=0) - 0.5) < 0.03
    moved = b + 0.5  # every dimension moves by half a standard deviation
    assert d.domain_auc(a, moved, seed=0) > 0.9
    assert d.domain_auc(a, moved, seed=0) == d.domain_auc(a, moved, seed=0)  # deterministic for a seed
    one_dim = b.copy()
    one_dim[:, 3] += 2.0
    assert d.domain_auc(a, one_dim, seed=0) > 0.85  # a shift in a single direction is enough


def features(ref, cur, cfg=CFG):
    backend = NativeBackend()
    return [
        backend.numeric("numeric", ref["numeric"], cur["numeric"], PERIODS, cfg),
        backend.categorical(
            "category", d.counts_of(ref["category"]), d.counts_of(cur["category"]), PERIODS, cfg
        ),
        backend.embedding("embedding", ref["embedding"], cur["embedding"], PERIODS, cfg),
    ]


def test_a_planted_shift_alarms_on_every_kind_of_feature():
    for seed in range(20):
        ref, cur = d.synthetic(n=4000, shift=0.6, seed=seed)
        got = features(ref, cur)
        assert [f.level for f in got] == [SHIFT, SHIFT, SHIFT], seed
        assert all(f.alarm and f.reasons for f in got)
    numeric = features(*d.synthetic(n=4000, shift=0.6, seed=0))[0]
    assert numeric.stats["psi"] > CFG.psi_alarm and numeric.stats["ks_d"] > CFG.ks_alarm
    assert (numeric.reference, numeric.current, numeric.n_reference) == ("train", "test", 4000)
    assert numeric.to_json()["alarm"] is True


def test_no_shift_raises_no_alarm_false_alarm_rate():
    """Two samples of the same distribution, 200 times: the alarm rate at the shipped thresholds.

    The thresholds are effect sizes, so the rate is far below the 1% of the p-value alone. The
    p-values themselves stay calibrated (about 5% fall below 0.05), which is what shows the tests
    are computed correctly."""
    runs, alarms, small_p = 200, {"numeric": 0, "category": 0, "embedding": 0}, 0
    worst_psi, worst_auc = 0.0, 0.0
    for seed in range(runs):
        ref, cur = d.synthetic(n=2000, shift=0.0, seed=1000 + seed)
        got = features(ref, cur)
        for f in got:
            alarms[f.feature] += f.alarm
        small_p += got[0].stats["ks_p"] < 0.05
        worst_psi = max(worst_psi, got[0].stats["psi"])
        worst_auc = max(worst_auc, got[2].stats["domain_auc"])
    assert alarms == {"numeric": 0, "category": 0, "embedding": 0}
    assert worst_psi < CFG.psi_moderate and worst_auc < 0.5 + (CFG.auc_alarm - 0.5) / 2
    assert 0.01 <= small_p / runs <= 0.10


def test_levels_between_stable_and_shift():
    rng = np.random.default_rng(3)
    ref = rng.normal(size=20_000)
    mild = NativeBackend().numeric("x", ref, rng.normal(loc=0.4, size=20_000), PERIODS, CFG)
    assert CFG.psi_moderate <= mild.stats["psi"] < CFG.psi_alarm
    assert mild.level == SHIFT and "KS" in mild.reasons[0]  # D of about 0.16 crosses its own threshold
    lenient = DriftConfig(ks_alarm=0.5)
    assert (
        NativeBackend().numeric("x", ref, rng.normal(loc=0.4, size=20_000), PERIODS, lenient).level
        == MODERATE
    )
    assert NativeBackend().numeric("x", ref, rng.normal(size=20_000), PERIODS, CFG).level == STABLE
    # a large sample makes a tiny difference significant; it is still not an alarm
    tiny = NativeBackend().categorical(
        "c", {"a": 500_000, "b": 500_000}, {"a": 505_000, "b": 495_000}, PERIODS, CFG
    )
    assert tiny.stats["p_value"] < 1e-6 and tiny.stats["tv"] == pytest.approx(0.005) and tiny.level == STABLE
    half = NativeBackend().categorical("c", {"a": 500, "b": 500}, {"a": 560, "b": 440}, PERIODS, CFG)
    assert half.level == MODERATE and not half.alarm


def collected(shift_validation=0.0, shift_test=0.6, n=3000) -> d.Collected:
    train, test = d.synthetic(n=n, shift=shift_test, seed=5)
    _, validation = d.synthetic(n=n, shift=shift_validation, seed=6)
    by_period = {"train": train, "validation": validation, "test": test}
    return d.Collected(
        numeric={
            "item_popularity": {p: s["numeric"] for p, s in by_period.items()},
            "price": {p: train["numeric"] for p in by_period},
            "history_length": {p: s["numeric"] for p, s in by_period.items()},
        },
        counts={
            "department": {p: d.counts_of(s["category"]) for p, s in by_period.items()},
            "category_l1": {p: d.counts_of(train["category"]) for p in by_period},
        },
        rows={p: n for p in by_period},
        embeddings={p: s["embedding"] for p, s in by_period.items()},
        embedding_means={p: s["embedding"].mean(axis=0) for p, s in by_period.items()},
        notes=["a note from the reader"],
        dataset_version="vtest",
        cuts={"validation": "2023-01-01", "test": "2023-06-01"},
    )


def test_report_and_lab_document():
    report = d.build_report(collected(), CFG)
    assert set(report["comparisons"]) == {"validation", "test"}
    test = {f["feature"]: f for f in report["comparisons"]["test"]}
    assert set(test) == {
        "item_popularity",
        "price",
        "history_length",
        "department",
        "category_l1",
        "text_embedding",
    }
    assert [name for name, f in test.items() if f["alarm"]] == [
        "item_popularity", "history_length", "department", "text_embedding",
    ]  # fmt: skip
    assert test["price"]["stats"]["psi"] == 0.0 and test["category_l1"]["stats"]["tv"] == 0.0
    assert not any(f["alarm"] for f in report["comparisons"]["validation"])
    json.dumps(report)  # plain data

    doc = d.lab_document(report)
    assert doc["kind"] == "drift" and doc["generated_at"]
    data = doc["data"]
    assert [s["id"] for s in data["sections"]] == [
        "train_vs_validation", "train_vs_test", "department_mix", "quantiles", "method",
    ]  # fmt: skip
    assert data["monitor"] == {
        "comparison": "train vs test",
        "features": 6,
        "features_in_alarm": 4,
        "in_alarm": ["item_popularity", "history_length", "department", "text_embedding"],
    }
    assert "validation: 0 of 6 features shifted" in data["summary"] and "test: 4 of 6" in data["summary"]
    rows = {r["feature"]: r for r in data["sections"][1]["blocks"][0]["rows"]}
    assert rows["price"]["level"] == "stable" and rows["price"]["why"] == "no threshold crossed"
    assert rows["department"]["psi"] is None and rows["department"]["tv"] > 0.1  # a blank, not a zero
    assert rows["text_embedding"]["auc"] > 0.7 and "AUC" in rows["text_embedding"]["why"]
    notes = [b["text"] for b in data["sections"][-1]["blocks"] if b["type"] == "note"]
    assert "a note from the reader" in notes
    json.dumps(doc, allow_nan=False)

    # the monitor reads exactly this block
    from reco.ops.monitors import ALARM, drift_reading

    assert drift_reading(doc).state == ALARM and drift_reading(doc).value == 4.0


def test_another_backend_can_replace_the_native_one():
    class Constant:
        name = "constant"

        def numeric(self, feature, reference, current, periods, cfg):
            return d.FeatureDrift(
                feature, "numeric", *periods, len(reference), len(current), {"psi": 9.0}, SHIFT, ("x",)
            )

        def categorical(self, feature, reference, current, periods, cfg):
            return d.FeatureDrift(feature, "categorical", *periods, 0, 0, {"tv": 0.0}, STABLE)

        def embedding(self, feature, reference, current, periods, cfg, means=None):
            return d.FeatureDrift(feature, "embedding", *periods, 0, 0, {"domain_auc": 0.5}, STABLE)

    report = d.build_report(collected(), CFG, backend=Constant())
    assert report["backend"] == "constant"
    assert [f["level"] for f in report["comparisons"]["test"]] == [SHIFT] * 3 + [STABLE] * 3
    assert d.lab_document(report)["data"]["monitor"]["features_in_alarm"] == 3


def test_config_is_validated_and_the_shipped_file_loads():
    assert d.parse_config(None) == DriftConfig()
    assert d.parse_config({"monitors": {"window_hours": 1}, "drift": {"bins": 5}}).bins == 5
    for bad in (
        {"bins": 1},
        {"psi_moderate": 0.5, "psi_alarm": 0.25},
        {"alpha": 0},
        {"auc_alarm": 0.5},
        {"nope": 1},
    ):
        with pytest.raises(ValueError):
            d.parse_config({"drift": bad})
    shipped = d.load_config()
    assert shipped.psi_moderate < shipped.psi_alarm and shipped.sample_rows >= 1000


def test_collect_reads_a_processed_dataset_with_duckdb(tmp_path):
    """A tiny SIMULATED dataset: 40 users, 30 items, the test period drawn from the last 10 items only."""
    import duckdb

    rng = np.random.default_rng(0)
    rows = []
    for user in range(40):
        for step in range(12):
            split = 0 if step < 8 else (1 if step < 10 else 2)
            item = int(rng.integers(0, 20)) if split < 2 else int(rng.integers(20, 30))
            rows.append((user, item, 1000 * step + user, split))
    con = duckdb.connect()
    con.execute("CREATE TABLE i (user_idx INTEGER, item_idx INTEGER, ts BIGINT, split TINYINT)")
    con.executemany("INSERT INTO i VALUES (?, ?, ?, ?)", rows)
    con.execute(
        """CREATE TABLE it AS SELECT range::INTEGER AS item_idx, (30 - range)::INTEGER AS n_train,
           CASE WHEN range = 3 THEN NULL ELSE 10.0 + range END AS price,
           CASE WHEN range < 20 THEN 'Books' ELSE 'Toys' END AS dept, (range % 3)::INTEGER AS category_l1_id
           FROM range(30)"""
    )
    con.execute(f"COPY i TO '{(tmp_path / 'interactions.parquet').as_posix()}' (FORMAT PARQUET)")
    con.execute(f"COPY it TO '{(tmp_path / 'items.parquet').as_posix()}' (FORMAT PARQUET)")
    con.close()
    (tmp_path / "manifest.json").write_text(
        json.dumps({"dataset_version": "tiny"}), encoding="utf-8", newline="\n"
    )
    (tmp_path / "split.json").write_text(
        json.dumps({"t_val": "a", "t_test": "b"}), encoding="utf-8", newline="\n"
    )
    vectors = rng.normal(size=(30, 6)).astype(np.float32)
    vectors[20:] += 3.0
    np.save(tmp_path / "text.npy", vectors)
    (tmp_path / "text.json").write_text(
        json.dumps({"dataset_version": "tiny", "model": "toy", "dim": 6}), encoding="utf-8", newline="\n"
    )

    cfg = DriftConfig(sample_rows=1000, embedding_rows=200)
    data = d.collect(tmp_path, cfg, embeddings=tmp_path / "text.npy")
    assert data.rows == {"train": 320, "validation": 80, "test": 80}
    assert data.dataset_version == "tiny" and data.cuts == {"validation": "a", "test": "b"}
    assert set(data.numeric) == {"item_popularity", "price", "history_length"}  # the helper column is gone
    # the sample is the whole period here, so exact facts can be checked
    assert sorted(data.numeric["history_length"]["train"].tolist()) == sorted(list(range(8)) * 40)
    assert sorted(data.numeric["history_length"]["test"].tolist()) == sorted([10, 11] * 40)
    assert data.numeric["item_popularity"]["test"].max() <= 10  # items 20 to 29 have n_train 10 down to 1
    assert np.isfinite(data.numeric["price"]["train"]).all() and len(data.numeric["price"]["train"]) <= 320
    assert data.counts["department"]["test"] == {"Toys": 80.0}
    assert data.counts["department"]["train"] == {"Books": 320.0}
    assert sum(data.counts["category_l1"]["train"].values()) == 320.0
    assert data.embeddings["test"].shape == (80, 6) and data.embedding_means["test"].mean() > 2.0
    assert abs(data.embedding_means["train"].mean()) < 1.0
    assert any("toy" in note for note in data.notes)

    report = d.build_report(data, cfg)
    test = {f["feature"]: f for f in report["comparisons"]["test"]}
    assert (
        test["department"]["alarm"] and test["item_popularity"]["alarm"] and test["text_embedding"]["alarm"]
    )
    assert test["history_length"][
        "alarm"
    ]  # grows by construction in a temporal split: see the document's note
    json.dumps(d.lab_document(report), allow_nan=False)

    # embeddings of another dataset version are refused, and their absence is a note, not an error
    (tmp_path / "text.json").write_text(
        json.dumps({"dataset_version": "other"}), encoding="utf-8", newline="\n"
    )
    other = d.collect(tmp_path, cfg, embeddings=tmp_path / "text.npy")
    assert other.embeddings == {} and "another dataset version" in other.notes[0]
    missing = d.collect(tmp_path, cfg, embeddings=tmp_path / "none.npy")
    assert missing.embeddings == {} and "not computed" in missing.notes[0]
    assert [f["feature"] for f in d.build_report(missing, cfg)["comparisons"]["test"]][-1] == "category_l1"
