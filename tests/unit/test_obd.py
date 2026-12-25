"""Open Bandit Dataset loader and experiment, on a synthetic copy of the file layout.

No test touches the network. The files written here follow the header of the official sample
(`,timestamp,item_id,position,click,propensity_score,user_feature_0..3,user-item_affinity_<item>`),
with a known click rate per item so that the estimates can be checked. One extra test reads the real
sample when it is on disk and is skipped otherwise.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from reco.data.benchmarks import obd
from reco.ope import obd_experiment as oe

N_ITEMS = 6
CTR = np.array([0.02, 0.05, 0.10, 0.20, 0.30, 0.40])
BTS = np.array([0.05, 0.05, 0.10, 0.15, 0.25, 0.40])  # the "Thompson" log prefers the better items


def _write_pair(root: Path, policy: str, campaign: str, n: int, seed: int, probs: np.ndarray) -> None:
    rng = np.random.default_rng(seed)
    folder = root / policy / campaign
    folder.mkdir(parents=True)
    item = rng.choice(N_ITEMS, size=n, p=probs)
    seconds = np.sort(rng.integers(0, 7 * 86_400, n))[
        ::-1
    ]  # written newest first: the loader must not assume order
    stamps = [
        f"2019-11-{24 + s // 86_400:02d} {s % 86_400 // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}.123456+00:00"
        for s in seconds
    ]
    frame = {
        "": np.arange(n),
        "timestamp": stamps,
        "item_id": item,
        "position": rng.integers(1, 4, n),
        "click": (rng.random(n) < CTR[item]).astype(int),
        "propensity_score": probs[item],
    }
    for j in range(4):
        frame[f"user_feature_{j}"] = [f"hash{v}" for v in rng.integers(0, 3 + j, n)]
    for a in range(N_ITEMS):
        frame[f"user-item_affinity_{a}"] = (rng.random(n) < 0.01).astype(float)
    pl.DataFrame(frame).write_csv(folder / f"{campaign}.csv")
    order = rng.permutation(N_ITEMS)  # item_context rows are not sorted either
    pl.DataFrame(
        {
            "": np.arange(N_ITEMS),
            "item_id": order,
            "item_feature_0": np.linspace(-1, 1, N_ITEMS)[order],
            "item_feature_1": [f"g{i // 2}" for i in order],
            "item_feature_2": [f"h{i % 2}" for i in order],
            "item_feature_3": ["same"] * N_ITEMS,
        }
    ).write_csv(folder / "item_context.csv")


@pytest.fixture(scope="module")
def sample(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("obd")
    _write_pair(root, "random", "men", 12_000, 1, np.full(N_ITEMS, 1 / N_ITEMS))
    _write_pair(root, "bts", "men", 12_000, 2, BTS)
    return root


def test_loader_follows_the_file_layout(sample):
    log = obd.load("random", "men", sample)
    assert len(log) == 12_000 and log.n_actions == N_ITEMS and log.len_list == 3
    assert log.behavior_policy == "random" and log.campaign == "men"
    assert set(np.unique(log.position)) == {0, 1, 2}  # the files count positions from 1
    assert log.action.min() == 0 and log.action.max() == N_ITEMS - 1
    assert set(np.unique(log.reward)) == {0.0, 1.0}
    assert np.allclose(log.pscore, 1 / N_ITEMS)
    assert log.user_features.shape == (12_000, 4) and log.user_features.max(axis=0).tolist() == [2, 3, 4, 5]
    assert log.affinity.shape == (12_000, N_ITEMS)
    # item features are indexed by item id whatever the row order of item_context.csv
    assert np.allclose(log.item_features[:, 0], np.linspace(-1, 1, N_ITEMS))
    assert log.item_features[:, 1].tolist() == [0, 0, 1, 1, 2, 2]
    assert log.timestamp.dtype == np.int64 and log.timestamp.min() >= 1_574_553_600_000  # 2019-11-24 UTC, ms
    ordered = log.sorted_by_time()
    assert (np.diff(ordered.timestamp) >= 0).all() and not (np.diff(log.timestamp) >= 0).all()
    assert sorted(ordered.action.tolist()) == sorted(log.action.tolist())
    part = log.take(np.arange(10))
    assert len(part) == 10 and part.item_features is log.item_features


def test_loader_rejects_what_it_cannot_trust(sample, tmp_path):
    with pytest.raises(ValueError):
        obd.load("ucb", "men", sample)
    with pytest.raises(ValueError):
        obd.load("random", "kids", sample)
    with pytest.raises(FileNotFoundError, match="download_sample"):
        obd.load("random", "women", sample)

    def broken(change) -> Path:
        root = tmp_path / f"case{len(list(tmp_path.iterdir()))}"
        _write_pair(root, "random", "men", 50, 3, np.full(N_ITEMS, 1 / N_ITEMS))
        path = root / "random" / "men" / "men.csv"
        change(pl.read_csv(path)).write_csv(path)
        return root

    for change in (
        lambda df: df.with_columns(pl.lit(0.0).alias("propensity_score")),
        lambda df: df.with_columns(pl.lit(1.5).alias("propensity_score")),
        lambda df: df.with_columns(pl.lit(4).alias("position")),
        lambda df: df.with_columns(pl.lit(N_ITEMS).alias("item_id")),
        lambda df: df.drop("user_feature_3"),
        lambda df: df.drop(f"user-item_affinity_{N_ITEMS - 1}"),
    ):
        with pytest.raises(ValueError):
            obd.load("random", "men", broken(change))


def test_describe_and_manifest(sample):
    info = obd.describe(sample)
    assert info["name"] == "obd" and len(info["pairs"]) == 2 and info["bytes"] > 0
    first = info["pairs"][0]
    assert (first["behavior_policy"], first["campaign"], first["rows"], first["n_actions"]) == (
        "random",
        "men",
        12_000,
        6,
    )
    assert first["first"].startswith("2019-11-24") and first["last"].startswith("2019-11-30")
    manifest = json.loads(obd.write_manifest(sample).read_text(encoding="utf-8"))
    assert manifest["page"] == obd.PAGE_URL and manifest["source"]["full_zip_downloaded"] is False
    assert "unverified" in manifest["licence"] and "Apache-2.0" in manifest["licence"]
    assert set(manifest["files"]) == {
        "random/men/men.csv",
        "random/men/item_context.csv",
        "bts/men/men.csv",
        "bts/men/item_context.csv",
    }
    assert all(len(f["sha256"]) == 64 for f in manifest["files"].values())
    assert manifest["bytes"] == info["bytes"]


def test_sample_listing_and_download_guard(monkeypatch, tmp_path):
    files = obd.sample_files()
    assert len(files) == 12 and len(set(files)) == 12
    assert "bts/women/women.csv" in files and "random/all/item_context.csv" in files
    assert obd.N_ACTIONS == {"all": 80, "men": 34, "women": 46}
    assert obd.FULL_ZIP_URL not in obd.SAMPLE_BASE and obd.SAMPLE_BASE.startswith(
        "https://raw.githubusercontent.com/"
    )

    import reco.data.download as download

    fetched = []
    monkeypatch.setattr(download, "remote_size", lambda url: 50 * 1024 * 1024)  # 12 files of 50 MB
    monkeypatch.setattr(download, "fetch_file", lambda url, dest: fetched.append(url))
    with pytest.raises(RuntimeError, match="limit"):
        obd.download_sample(tmp_path)
    assert fetched == []  # nothing is fetched once the announced size is over 200 MB


def test_experiment_reports_not_run_without_files(tmp_path):
    out = oe.run(root=tmp_path)
    assert (
        out["status"] == "not run"
        and out["campaigns"] == []
        and "no Open Bandit Dataset files" in out["reason"]
    )


def test_experiment_building_blocks(sample):
    random_log = obd.load("random", "men", sample)
    bts_log = obd.load("bts", "men", sample)
    freq = oe.position_action_frequencies(bts_log)
    assert freq.shape == (3, N_ITEMS) and np.allclose(freq.sum(axis=1), 1.0)
    assert np.abs(freq - BTS[None, :]).max() < 0.03
    ctr = oe.shrunk_ctr(random_log, np.arange(len(random_log)), prior=1.0)
    assert ctr.shape == (3, N_ITEMS) and np.abs(ctr.mean(axis=0) - CTR).max() < 0.05
    heavy = oe.shrunk_ctr(random_log, np.arange(len(random_log)), prior=1e9)
    assert np.allclose(heavy, random_log.reward.mean(), atol=1e-4)  # all prior: the overall rate
    q = oe.crossfit_ctr(random_log, seed=0)
    assert q.shape == (len(random_log), N_ITEMS) and ((q >= 0) & (q <= 1)).all()
    feats = oe.linear_features(random_log)
    assert feats.shape == (len(random_log), N_ITEMS, 5) and (feats[:, :, 0] == 1).all()
    assert np.array_equal(feats[:, 0, 3], (random_log.position == 1).astype(float))


def test_experiment_recovers_known_click_rates(sample):
    out = oe.run(root=sample, campaigns=("men",), seed=0)
    assert out["status"] == "ran" and len(out["campaigns"]) == 1
    c = out["campaigns"][0]
    assert (
        c["simulated"] is False and c["n_actions"] == N_ITEMS and c["rows_random"] == c["rows_bts"] == 12_000
    )
    true_bts, true_random = float(BTS @ CTR), float(CTR.mean())
    assert abs(c["on_policy"]["bts"]["value"] - true_bts) < 0.02
    rows = {(r["policy"], r["estimator"]): r for r in c["estimates"]}
    bts_name, random_name = "Bernoulli TS (logged, week average)", "Uniform random (logged)"
    # the Thompson-like policy from the random log
    for name in ("replay", "ips", "snips", "clipped_ips", "dr", "switch_dr"):
        r = rows[(bts_name, name)]
        assert abs(r["value"] - true_bts) < 0.03, name
        assert r["ci_low"] < r["value"] < r["ci_high"] and r["truth"] == c["on_policy"]["bts"]["value"]
    assert rows[(bts_name, "ips")]["covers_truth"] and rows[(bts_name, "dr")]["covers_truth"]
    # the random policy from the Thompson-like log, with the logged propensities
    for name in ("ips", "snips", "clipped_ips", "dr"):
        assert abs(rows[(random_name, name)]["value"] - true_random) < 0.03, name
    assert rows[(random_name, "ips")]["max_weight"] == pytest.approx((1 / N_ITEMS) / BTS.min())
    # the uncorrected Thompson log would have said something else
    assert abs(c["on_policy"]["bts"]["value"] - true_random) > 0.05
    # new policies: a greedy ranker fitted on the first half finds the best item
    greedy = rows[("epsilon-greedy(0.1) over a click-rate ranker (B1)", "snips")]
    assert greedy["truth"] is None and greedy["covers_truth"] is None
    assert abs(greedy["value"] - (0.9 * CTR.max() + 0.1 * CTR.mean())) < 0.06
    replay = c["bernoulli_ts_replay"]
    assert replay["events"] == 12_000 and 0 < replay["matched"] < 12_000 and replay["value"] > true_random
    json.dumps(out)


def test_real_sample_matches_the_recorded_facts():
    """Runs only where the official sample has been fetched into data/benchmarks/obd/."""
    if not (obd.OBD_DIR / "random" / "men" / "men.csv").is_file():
        pytest.skip("Open Bandit Dataset sample not on disk")
    for campaign, n_actions in obd.N_ACTIONS.items():
        if not (obd.OBD_DIR / "random" / campaign / f"{campaign}.csv").is_file():
            continue
        log = obd.load("random", campaign)
        assert len(log) == 10_000 and log.n_actions == n_actions
        assert np.allclose(log.pscore, 1.0 / n_actions)  # the random policy is uniform over the items
        assert 0.001 < log.reward.mean() < 0.02
