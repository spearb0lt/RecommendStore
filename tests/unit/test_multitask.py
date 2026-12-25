"""The multi-task ranker's torch-free half: metrics, feature rows, the two data preparations, the tree
baseline and the Lab document. The network itself is tested in test_multitask_train.py."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import polars as pl
import pytest

from reco.rank import multitask as M
from reco.rank import multitask_data as D
from reco.rank import multitask_metrics as mm
from reco.rank import multitask_report as R
from reco.rank.multitask_sim import prepare_sim
from reco.sim.world import World

DAY = 86_400_000


def test_serving_side_modules_do_not_import_torch():
    code = (
        "import sys\n"
        "import reco.rank.multitask, reco.rank.multitask_data, reco.rank.multitask_metrics\n"
        "import reco.rank.multitask_report, reco.rank.multitask_sim, reco.rank.multitask_cli\n"
        "bad = [m for m in ('torch', 'gymnasium') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-2000:]


# --------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------


def _auc_by_pairs(y, p, w=None):
    w = np.ones(len(y)) if w is None else w
    pos, neg = np.flatnonzero(y > 0), np.flatnonzero(y == 0)
    wins = sum(w[i] * w[j] * (1.0 if p[i] > p[j] else 0.5 if p[i] == p[j] else 0.0) for i in pos for j in neg)
    return wins / (w[pos].sum() * w[neg].sum())


def test_auc_counts_ties_as_half_and_honours_weights():
    rng = np.random.default_rng(0)
    y = (rng.random(120) < 0.3).astype(int)
    p = np.round(rng.random(120) + 0.3 * y, 1)  # rounding makes many ties
    w = rng.integers(0, 4, 120).astype(float)
    assert mm.auc(y, p) == pytest.approx(_auc_by_pairs(y, p))
    assert mm.auc(y, p, w) == pytest.approx(_auc_by_pairs(y, p, w))
    # integer weights are the same as repeating rows
    assert mm.auc(y, p, w) == pytest.approx(mm.auc(np.repeat(y, w.astype(int)), np.repeat(p, w.astype(int))))
    assert mm.auc(y, np.full(120, 0.2)) == pytest.approx(0.5)
    assert mm.auc(y, y.astype(float)) == pytest.approx(1.0)
    assert np.isnan(mm.auc(np.zeros(5), rng.random(5)))


def test_log_loss_and_calibration_error_on_known_cases():
    y = np.array([1, 0, 0, 1])
    p = np.array([0.8, 0.1, 0.4, 0.5])
    assert mm.log_loss(y, p) == pytest.approx(-(np.log(0.8) + np.log(0.9) + np.log(0.6) + np.log(0.5)) / 4)
    assert np.isfinite(mm.log_loss(y, np.array([1.0, 0.0, 1.0, 0.0])))  # clipped, not infinite
    # a constant prediction is one bin: the error is the gap between it and the base rate
    rng = np.random.default_rng(1)
    labels = (rng.random(50_000) < 0.02).astype(int)
    assert mm.ece(labels, np.full(50_000, 0.05)) == pytest.approx(abs(0.05 - labels.mean()))
    # labels drawn from the predictions are calibrated up to sampling noise; doubled predictions are not
    q = rng.beta(1, 30, 200_000)
    drawn = (rng.random(200_000) < q).astype(int)
    assert mm.ece(drawn, q) < 0.002 < 0.02 < mm.ece(drawn, np.minimum(2 * q, 1.0))
    table = mm.reliability(drawn, q, bins=10)
    assert len(table) == 10 and sum(b["n"] for b in table) == 200_000
    assert all(b["observed_low"] <= b["observed"] <= b["observed_high"] for b in table)
    assert sum(b["observed_low"] <= b["predicted"] <= b["observed_high"] for b in table) >= 8


def test_bootstrap_is_paired_and_respects_clusters():
    rng = np.random.default_rng(2)
    n = 6000
    q = rng.beta(2, 8, n)
    y = (rng.random(n) < q).astype(int)
    preds = {
        "good": q,
        "noisy": np.clip(q + rng.normal(0, 0.15, n), 0.01, 0.99),
        "base": np.full(n, y.mean()),
    }
    out = mm.evaluate(y, preds, reference="good", floor="base", n_boot=120, seed=0)
    for name, row in out.items():
        for key in ("auc", "log_loss", "ratio", "rel_log_loss"):
            assert row[key]["ci_low"] <= row[key]["value"] <= row[key]["ci_high"], (name, key)
        # a calibration error cannot go below zero, so its interval need not hold a point value of 0
        assert 0 <= row["ece"]["ci_low"] <= row["ece"]["ci_high"] and row["rel_ece"]["ci_high"] > 0
    assert out["good"]["delta_log_loss"] == {"value": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    assert out["base"]["rel_log_loss"]["value"] == pytest.approx(1.0) and out["base"]["auc"]["value"] == 0.5
    assert mm.verdict(out["noisy"]["delta_log_loss"]) == "worse"
    assert mm.verdict(out["good"]["delta_log_loss"]) == "not separated"
    assert mm.verdict({"ci_low": -0.2, "ci_high": -0.1}) == "better"
    # the paired difference is far tighter than the two separate intervals suggest
    separate = out["noisy"]["log_loss"]["ci_high"] - out["noisy"]["log_loss"]["ci_low"]
    paired = out["noisy"]["delta_log_loss"]["ci_high"] - out["noisy"]["delta_log_loss"]["ci_low"]
    assert paired < separate
    # rows that are copies of each other carry no extra information: with clusters the interval stays
    # as wide as for the original rows, without them it shrinks
    y4, p4 = np.tile(y, 4), {k: np.tile(v, 4) for k, v in preds.items()}
    width = lambda r: r["good"]["auc"]["ci_high"] - r["good"]["auc"]["ci_low"]  # noqa: E731
    clustered = mm.evaluate(y4, p4, groups=np.tile(np.arange(n), 4), n_boot=120, seed=0)
    naive = mm.evaluate(y4, p4, n_boot=120, seed=0)
    assert width(clustered) == pytest.approx(width(out), rel=0.05) and width(naive) < 0.7 * width(clustered)


# --------------------------------------------------------------------------------------
# store features
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def world() -> World:
    return World.synthetic(seed=0)


def test_store_features_are_built_from_the_history_and_the_item_table(world):
    items = M.StoreItems.from_catalog(world.public)
    history = np.full((2, 6), -1)
    history[0, 2:] = [3, 11, 3, 40]  # request 1 is a new visitor
    cand = np.array([[3, 7, 19], [5, 6, 7]])
    x = M.store_features(items, history, cand, position=np.array([[0, 1, 2]]))
    names = [*M.STORE_CATEGORICAL, *M.STORE_DENSE]
    assert x.shape == (6, len(names)) and x.dtype == np.float32 and np.isfinite(x).all()
    col = {n: x[:, i].reshape(2, 3) for i, n in enumerate(names)}
    top = np.asarray(items.cardinalities)
    assert (x[:, : len(top)] >= 0).all() and (x[:, : len(top)] < top).all()
    assert col["cat_l1"][0].tolist() == (world.item_cat_l1[cand[0]] + 1).tolist()
    assert col["position"].tolist() == [[1, 2, 3], [1, 2, 3]]
    hist_l1 = world.item_cat_l1[[3, 11, 3, 40]]
    want = [(hist_l1 == world.item_cat_l1[c]).mean() for c in cand[0]]
    assert col["category_share"][0] == pytest.approx(want)
    assert col["last_same_shelf"][0].tolist() == (world.item_cat[cand[0]] == world.item_cat[40]).tolist()
    ref = np.log(world.item_price[[3, 11, 3, 40]]).mean()
    assert col["price_gap"][0] == pytest.approx(np.log(world.item_price[cand[0]]) - ref, abs=1e-5)
    assert col["history_len"][0] == pytest.approx(4 / 6) and (col["new_visitor"][0] == 0).all()
    # the new visitor: no history features, flagged
    for name in ("category_share", "shelf_share", "price_gap", "price_gap_last", "history_len"):
        assert (col[name][1] == 0).all(), name
    assert (col["new_visitor"][1] == 1).all() and (col["history_bucket"][1] == 0).all()
    # one request alone gives the rows it gives inside a batch; an unknown slot is code 0
    alone = M.store_features(items, history[0], cand[0], position=np.array([0, 1, 2]))
    assert np.array_equal(alone, x[:3])
    assert (M.store_features(items, history[0], cand[0], position=None)[:, 2] == 0).all()
    assert (M.store_features(items, history[0], cand[0], position=99)[:, 2] == 0).all()
    with pytest.raises(ValueError, match="histories"):
        M.store_features(items, history, cand[:1])


def test_store_items_and_spec_round_trip(world, tmp_path):
    items = M.StoreItems.from_catalog(world.public)
    back = M.StoreItems.load(items.save(tmp_path / "items.npz"))
    assert all(np.array_equal(getattr(items, k), getattr(back, k)) for k in items.__dataclass_fields__)
    spec = M.store_spec(items, "sim", simulated=True, meta={"note": "x"})
    assert spec.tasks == ("click", "cart", "purchase") and spec.width == 17
    assert M.FeatureSpec.load(spec.save(tmp_path / "spec.json")) == spec
    with pytest.raises(ValueError):
        M.FeatureSpec("x", False, ("a",), "row", ("c",), (), ("d",))


# --------------------------------------------------------------------------------------
# REES46: labels and leakage
# --------------------------------------------------------------------------------------

T_VAL, T_TEST = 100 * DAY, 110 * DAY


def _events(rows: list[tuple]) -> dict[str, np.ndarray]:
    """(day, user, session, item, kind, category, price) -> event arrays; the split follows the day."""
    rows = sorted(rows)
    ts = np.array([int(r[0] * DAY) for r in rows], dtype=np.int64)
    return {
        "ts": ts,
        "user_id": np.array([r[1] for r in rows]),
        "session_id": np.array([r[2] for r in rows]),
        "item_id": np.array([r[3] for r in rows]),
        "kind": np.array([r[4] for r in rows]),
        "category": np.array([r[5] for r in rows]),
        "brand": np.array([r[3] % 3 for r in rows]),
        "department": np.array([r[5] % 2 for r in rows]),
        "price": np.array([float(r[6]) for r in rows]),
        "split": np.where(ts < T_VAL, 0, np.where(ts < T_TEST, 1, 2)).astype(np.int8),
    }


V, C, P = D.VIEW, D.CART, D.PURCHASE


def test_sum_before_counts_strictly_earlier_events_of_the_same_key():
    rng = np.random.default_rng(0)
    key, ts, value = rng.integers(0, 6, 300), rng.integers(0, 40, 300), rng.random(300)
    want = [value[(key == key[i]) & (ts < ts[i])].sum() for i in range(300)]
    assert D.sum_before(key, ts, value) == pytest.approx(want)
    assert len(D.sum_before(key[:0], ts[:0], value[:0])) == 0


def test_rees46_labels_follow_the_funnel_rules():
    ev = _events(
        [
            (1.0, 1, 10, 100, V, 7, 20.0),  # viewed, carted, bought
            (1.1, 1, 10, 100, C, 7, 20.0),
            (1.2, 1, 10, 100, P, 7, 20.0),
            (1.3, 1, 10, 100, V, 7, 20.0),  # second view in the session: no new row
            (2.0, 2, 20, 100, V, 7, 20.0),  # viewed, bought without a logged cart
            (2.1, 2, 20, 100, P, 7, 20.0),
            (3.0, 3, 30, 101, V, 7, 50.0),  # viewed only
            (4.0, 4, 40, 102, C, 8, 9.0),  # carted before the view: does not count
            (4.1, 4, 40, 102, V, 8, 9.0),
            (5.0, 5, 50, 103, P, 8, 9.0),  # bought without any view: no row
            (99.9, 6, 60, 101, V, 7, 50.0),  # viewed in train, carted after the cut: not counted
            (100.1, 6, 60, 101, C, 7, 50.0),
            (100.2, 7, 70, 101, V, 7, 50.0),  # a validation row
            (100.3, 7, 70, 101, C, 7, 50.0),
        ]
    )
    data = D.rees46_table(ev, min_count=1)
    assert data.spec.tasks == ("cart", "purchase") and not data.spec.simulated
    assert data.y.tolist() == [[1, 1], [1, 1], [0, 0], [0, 0], [0, 0], [1, 0]]
    assert data.split.tolist() == [0, 0, 0, 0, 0, 1]
    meta = data.spec.meta
    assert meta["purchases_without_logged_cart"] == 1 and meta["rows_with_outcome_after_period_end"] == 1
    assert meta["session_items_purchased"] == 3 and meta["session_items_purchased_without_a_row"] == 1
    assert len(np.unique(data.group)) == 6


def _random_events(seed: int = 0, n: int = 1500) -> list[tuple]:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        user = int(rng.integers(0, 60))
        day = float(np.round(rng.uniform(0, 120), 3))
        item = int(rng.integers(0, 25))
        kind = int(rng.choice([V, V, V, C, P]))
        rows.append((day, user, user * 10 + int(day // 15), item, kind, item % 5, 5.0 + item))
    return rows


def test_rees46_features_use_nothing_from_the_future_or_from_later_periods():
    rows = _random_events()
    full = D.rees46_table(_events(rows), min_count=1)
    name = {n: i for i, n in enumerate(full.spec.feature_names)}

    # 1. history features of a row do not depend on anything that happens at or after its view: drop
    #    every event from day 60 on and the rows before day 60 keep their values. (Vocabularies, price
    #    bands and the priors of the item rates are statistics of the whole training period.)
    early = D.rees46_table(_events([r for r in rows if r[0] < 60]), min_count=1)
    stable = [c for n, c in name.items() if n.startswith(("session_", "user_", "price_vs_session"))]
    stable += [name["log_price"], name["hour"], name["weekday"]]
    assert len(stable) == 14 and 0 < len(early) < len(full)
    assert np.allclose(full.x[: len(early)][:, stable], early.x[:, stable], atol=1e-6)

    # 2. item statistics stop at the training cut: deleting every validation and test OUTCOME event
    #    leaves the item columns of all rows unchanged (those rows only ever saw training events)
    no_late_outcomes = D.rees46_table(_events([r for r in rows if r[0] < 100 or r[4] == V]), min_count=1)
    items = [name[n] for n in ("item_view_share", "item_cart_rate", "item_purchase_rate")]
    assert len(no_late_outcomes) == len(full)
    assert np.allclose(full.x[:, items], no_late_outcomes.x[:, items], atol=1e-7)

    # 3. a training row never sees its own outcome: removing all carts and purchases of one
    #    (session, item) leaves that row's features as they were
    ev = _events(rows)
    target = next(i for i in range(len(full)) if full.y[i, 1] == 1 and full.split[i] == 0)
    first_views = D.rees46_table(ev, min_count=1)
    assert np.array_equal(first_views.x, full.x)
    order = sorted(rows)
    seen, row_events = set(), []
    for r in order:
        if r[4] == V and (r[2], r[3]) not in seen:
            seen.add((r[2], r[3]))
            row_events.append(r)
    row_events.sort()
    session, item = row_events[target][2], row_events[target][3]
    without = [r for r in rows if not (r[2] == session and r[3] == item and r[4] != V)]
    changed = D.rees46_table(_events(without), min_count=1)
    assert changed.y[target].tolist() == [0, 0]
    rates = [name["item_cart_rate"], name["item_purchase_rate"]]
    others = [c for c in range(full.x.shape[1]) if c not in rates]
    assert np.allclose(changed.x[target, others], full.x[target, others], atol=1e-7)
    # the two rates move only through their prior (the training-period base rate lost one positive in
    # a few hundred rows); the row's own outcome entering its item counts would move them ten times more
    assert np.abs(changed.x[target, rates] - full.x[target, rates]).max() < 1.0 / (full.split == 0).sum()
    assert 1.0 / (full.split == 0).sum() < 0.1 / (D.RATE_PRIOR + 25)
    full.check()


def test_prepare_rees46_reads_a_benchmark_file_and_keeps_user_samples_whole(tmp_path):
    ev = _events(_random_events(seed=1))
    kinds = np.array(["view", "cart", "purchase"])
    frame = pl.DataFrame(
        {
            "ts": ev["ts"],
            "user_id": ev["user_id"].astype(np.int64),
            "session_id": ev["session_id"].astype(np.int64),
            "item_id": ev["item_id"].astype(np.int64),
            "event": kinds[ev["kind"]],
            "category_id": ev["category"].astype(np.int64),
            "price": ev["price"].astype(np.float32),
            "brand": [None if b == 0 else f"brand{b}" for b in ev["brand"]],
            "category_code": [f"dept{d}.shelf" for d in ev["department"]],
            "transaction_id": pl.Series([None] * len(ev["ts"]), dtype=pl.Int64),
            "split": ev["split"],
        }
    )
    path = tmp_path / "events.parquet"
    frame.write_parquet(path)
    data = D.prepare_rees46(path, name="toy", out_dir=tmp_path / "out", min_count=1)
    direct = D.rees46_table(ev, min_count=1)
    assert np.array_equal(data.y, direct.y) and np.array_equal(data.split, direct.split)
    dense = slice(data.spec.n_cat, None)
    assert np.allclose(data.x[:, dense], direct.x[:, dense], atol=1e-5)
    back = D.FunnelData.load(tmp_path / "out")
    assert np.array_equal(back.x, data.x) and back.spec == data.spec and back.truth is None
    half = D.prepare_rees46(path, name="toy", user_sample_pct=50, save=False)
    assert 0 < len(half) < len(data) and half.spec.meta["user_sample_pct"] == 50
    with pytest.raises(FileNotFoundError):
        D.prepare_rees46(tmp_path / "missing.parquet")


# --------------------------------------------------------------------------------------
# simulated logs
# --------------------------------------------------------------------------------------


def test_simulated_log_rows_are_labelled_nested_and_match_the_truth(world, tmp_path):
    data, items = prepare_sim(world, n_requests=6000, slate=4, pool=12, batch=1000, seed=3, out_dir=tmp_path)
    assert data.spec.simulated and data.spec.source == "sim" and "SIMULATED" in data.spec.meta["label"]
    assert len(data) == 24_000 and data.spec.tasks == ("click", "cart", "purchase")
    assert (data.y[:, 1] <= data.y[:, 0]).all() and (data.y[:, 2] <= data.y[:, 1]).all()
    # the split is by request order and a request never straddles two periods
    assert (np.diff(data.split) >= 0).all() and np.bincount(data.split).tolist() == [19_200, 2400, 2400]
    assert all(len(np.unique(data.split[data.group == g])) == 1 for g in (0, 4799, 4800, 5399, 5400, 5999))
    assert set(data.spec.meta["logging_policies"]) == {"uniform", "popular", "category"}
    assert (data.propensity > 0).all() and (data.propensity <= 1).all()
    # truth: entry-space probabilities are the products of the conditional ones, and labels follow them
    t = data.truth.astype(np.float64)
    assert np.allclose(t[:, 1], t[:, 3] * t[:, 4], atol=1e-6) and np.allclose(
        t[:, 2], t[:, 1] * t[:, 5], atol=1e-6
    )
    clicks = data.y[:, 0].sum()
    assert abs(clicks - t[:, 0].sum()) < 4 * np.sqrt((t[:, 0] * (1 - t[:, 0])).sum())
    # the slot is the logged slot
    assert data.x[:8, 2].tolist() == [1, 2, 3, 4, 1, 2, 3, 4]
    back = D.FunnelData.load(tmp_path)
    assert np.array_equal(back.truth, data.truth) and back.spec.simulated
    assert bool(np.load(tmp_path / "data.npz")["simulated"])
    assert np.array_equal(M.StoreItems.load(tmp_path / "items.npz").cat, items.cat)
    again, _ = prepare_sim(world, n_requests=6000, slate=4, pool=12, batch=1000, seed=3, save=False)
    assert np.array_equal(again.x, data.x) and np.array_equal(again.y, data.y)


# --------------------------------------------------------------------------------------
# tree baseline, evaluation, Lab document
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def planted() -> D.FunnelData:
    return D.synthetic_funnel(n=12_000, seed=0)


def test_synthetic_funnel_is_nested_with_known_probabilities(planted):
    assert planted.spec.simulated and planted.truth.shape == (12_000, 6)
    assert (planted.y[:, 1:] <= planted.y[:, :-1]).all()
    t = planted.truth.astype(np.float64)
    assert np.allclose(t[:, 2], t[:, 3] * t[:, 4] * t[:, 5], atol=1e-6)
    assert abs(planted.y[:, 0].mean() - t[:, 0].mean()) < 0.02
    assert np.bincount(planted.split).tolist() == [9600, 1200, 1200]


@pytest.fixture(scope="module")
def evaluated(planted) -> dict:
    rng = np.random.default_rng(0)
    tree, report = R.fit_lightgbm(planted, threads=2, rounds=60, patience=10)
    assert tree.shape == planted.y.shape and set(report["stages"]) == set(planted.spec.tasks)
    truth = planted.truth[:, :3]
    stand_in = np.clip(
        truth * np.exp(rng.normal(0, 0.2, truth.shape)), 1e-4, 0.999
    )  # no network in this file
    preds = {"multitask": stand_in, "lightgbm": tree}
    cond = {"multitask": planted.truth[:, 3:], "conditional_chain": np.clip(planted.truth[:, 3:] + 0.1, 0, 1)}
    training = {"device": "cpu", "torch": "n/a", "seconds": 1.0, "lightgbm": report, "fits": {}}
    return R.evaluate_source(planted, preds, cond, training, n_boot=40, seed=0)


def test_evaluation_scores_every_stage_over_the_whole_entry_space(planted, evaluated):
    assert evaluated["simulated"] and evaluated["label"] == "Simulated data"
    assert evaluated["test_rows"] == 1200 and evaluated["tasks"] == ["click", "cart", "purchase"]
    te = planted.rows(D.TEST)
    for k, task in enumerate(evaluated["tasks"]):
        stage = evaluated["stages"][task]
        assert stage["positives"] == int(planted.y[te, k].sum())  # all test rows, not the clicked ones
        models = stage["models"]
        assert set(models) == {"base_rate", "multitask", "lightgbm", "oracle"}
        assert models["base_rate"]["rel_log_loss"]["value"] == pytest.approx(1.0)
        assert models["oracle"]["log_loss"]["value"] <= models["multitask"]["log_loss"]["value"]
        assert models["multitask"]["explained"]["value"] > models["base_rate"]["explained"]["value"]
        assert models["lightgbm"]["vs_multitask"] in ("better", "worse", "not separated")
    # the tree baseline learns the first two stages from main effects
    assert evaluated["stages"]["click"]["models"]["lightgbm"]["auc"]["value"] > 0.7
    contrast = evaluated["conditional_contrast"]
    assert [c["stage"] for c in contrast] == ["cart", "purchase"]
    assert contrast[0]["models"]["multitask"]["rmse_all"] == pytest.approx(0.0, abs=1e-6)
    assert contrast[0]["models"]["conditional_chain"]["rmse_all"] > 0.05


def test_lab_document_marks_simulated_results_and_is_plain_json(evaluated, tmp_path):
    doc = R.lab_doc([evaluated])
    assert doc["kind"] == "multitask"
    assert {"label": "Simulated data", "tone": "warning"} in doc["data"]["badges"]
    assert doc["data"]["summary"].startswith("Part of this page is SIMULATED")
    text = json.dumps(doc, allow_nan=False)  # no NaN, no NumPy types
    assert "SIMULATED DATA" in text
    ids = [s["id"] for s in doc["data"]["sections"]]
    assert ids[0] == "model" and ids[-1] == "limits" and "synthetic_metrics" in ids
    assert "synthetic_reliability" in ids and "synthetic_selection" in ids
    types = {b["type"] for s in doc["data"]["sections"] for b in s["blocks"]}
    assert {"table", "line", "kv", "note"} <= types
    metrics = next(s for s in doc["data"]["sections"] if s["id"] == "synthetic_metrics")
    assert len(metrics["blocks"]) == 3
    row = metrics["blocks"][2]["rows"][0]
    assert row["model"].startswith("Multi-task") and set(row["auc"]) == {"value", "ci_low", "ci_high"}
    # a result on real events carries no simulated badge
    real = json.loads(json.dumps(evaluated))
    real.update(simulated=False, source="rees46_electronics", label="Real events")
    real_doc = R.lab_doc([real])
    assert all(b["label"] != "Simulated data" for b in real_doc["data"]["badges"])
    assert not real_doc["data"]["summary"].startswith("Part of this page is SIMULATED")
    both = R.lab_doc([evaluated, real])
    assert both["data"]["sections"][1]["id"].startswith("rees46")  # real data first
    with pytest.raises(ValueError):
        R.lab_doc([])


def test_report_runs_from_saved_predictions(planted, tmp_path):
    root = tmp_path / "multitask" / "synthetic"
    planted.save(root)
    np.savez_compressed(root / "predictions_torch.npz", p__multitask=planted.truth[:, :3])
    result = R.run_source("synthetic", n_boot=20, root=root, threads=2)
    assert (root / "results.json").is_file() and (root / "predictions_lightgbm.npz").is_file()
    assert set(result["stages"]["purchase"]["models"]) >= {"multitask", "lightgbm", "base_rate"}
    saved = json.loads((root / "results.json").read_text(encoding="utf-8"))
    assert saved["simulated"] is True and saved["training"]["lightgbm"]["stages"]["click"]["rounds"] >= 1
