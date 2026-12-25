"""The demonstrations of PLAN.md section 9.3 and the Lab document built from them (SIMULATED DATA).

The demonstrations run here at a fraction of the published replication counts, so the bounds are
wider than the published numbers; they still fail if a claim stops being true."""

from __future__ import annotations

import json

import numpy as np
import pytest
from typer.testing import CliRunner

from reco.experiments import SIMULATED_LABEL, demo, labdoc
from reco.experiments.cli import app

BLOCK_FIELDS = {
    "cards": {"items"},
    "table": {"columns", "rows"},
    "line": {"x_label", "y_label", "series"},
    "note": {"tone", "text"},
    "kv": {"rows"},
    "code": {"text"},
}
TONES = {"neutral", "info", "warning", "success", "danger"}


@pytest.fixture(scope="module")
def results():
    return demo.run_demo(scale=0.12)


def test_the_demo_is_reproducible_from_its_seed():
    a, b = demo.run_demo(seed=7, scale=0.02), demo.run_demo(seed=7, scale=0.02)
    a.pop("seconds"), b.pop("seconds")
    assert json.dumps(a, sort_keys=True, default=float) == json.dumps(b, sort_keys=True, default=float)
    one = demo.demo_peeking(np.random.default_rng(1), 0.05)["null"]["naive"]
    assert one == demo.demo_peeking(np.random.default_rng(1), 0.05)["null"]["naive"]
    assert one != demo.demo_peeking(np.random.default_rng(2), 0.05)["null"]["naive"]  # the seed matters


def test_aa_holds_its_false_positive_rate(results):
    aa = results["aa"]
    for method in ("welch", "cuped", "delta"):
        cell = aa["fpr"][method]
        assert cell["ci_low"] <= 0.05 <= cell["ci_high"] + 0.01, method  # consistent with alpha
        assert cell["value"] < 0.085
    assert aa["fpr"]["naive"]["ci_low"] > 0.05  # impressions are not independent
    cal = aa["calibration"]
    assert (
        np.abs(np.asarray(cal["share"]["delta"]) - np.asarray(cal["nominal"])).max() < 0.07
    )  # uniform p-values


def test_cuped_and_power(results):
    for row in results["cuped"]["rows"]:
        assert row["measured"] == pytest.approx(row["theory"], abs=0.12)
        assert row["ci_width_ratio"] == pytest.approx(np.sqrt(row["theory"]), abs=0.03)
    rhos = [r["rho"] for r in results["cuped"]["rows"]]
    assert rhos == sorted(rhos)  # a longer pre-period is a better covariate
    power = results["power"]["power"]
    for method in power:
        values = [c["value"] for c in power[method]]
        assert values[-1] > 0.9 and values[0] < 0.35 and values[-1] > values[0]
    assert sum(c["value"] for c in power["cuped"]) > sum(c["value"] for c in power["welch"])


def test_peeking_inflates_the_naive_test_and_not_the_sequential_one(results):
    pk = results["peeking"]
    null, alt = pk["null"], pk["alt"]
    assert null["naive"][-1]["value"] > 0.25  # five times alpha or worse
    assert null["sequential"][-1]["ci_low"] <= pk["alpha"] and null["sequential"][-1]["value"] <= 0.07
    assert null["fixed"]["ci_low"] <= pk["alpha"] <= null["fixed"]["ci_high"] + 0.01
    assert null["coverage"]["value"] >= 0.93 and alt["coverage"]["value"] >= 0.93
    naive = [c["value"] for c in null["naive"]]
    assert naive == sorted(naive)  # each look can only add false alarms
    sched = null["schedule"]
    assert sched[0]["looks"] == 1 and sched[-1]["looks"] == pk["looks"]
    assert sched[-1]["naive"]["value"] > sched[0]["naive"]["value"] + 0.15
    assert all(s["sequential"]["value"] <= 0.07 for s in sched)
    # with a real effect the sequential test has power, less than the fixed-horizon test, and stops early
    assert 0.4 < alt["sequential"][-1]["value"] < alt["fixed"]["value"]
    assert alt["mean_stop"] < pk["n_max"] and alt["median_stop_rejected"] < pk["n_max"]
    assert alt["ci_width_sequential"] > alt["ci_width_fixed"]


def test_interleaving_beats_ab_at_equal_traffic(results):
    il = results["interleaving"]
    ab = np.array([c["value"] for c in il["effect"]["ab"]])
    inter = np.array([c["value"] for c in il["effect"]["il"]])
    assert il["effect"]["true_lift"] > 0.05 and abs(il["null"]["true_lift"]) < 0.02
    assert (inter >= ab - 0.05).all() and inter[il["grid"].index(1000)] > ab[il["grid"].index(1000)] + 0.3
    assert inter[-1] > 0.95 and ab[-1] > 0.8  # both get there with enough traffic
    assert il["n80_interleaving"] < il["n80_ab"] and il["traffic_ratio"] > 2.5
    # a significant result points the right way
    assert il["effect"]["il_right"][-1]["value"] == pytest.approx(inter[-1])
    assert (
        max(c["value"] for c in il["null"]["il"]) < 0.13 and max(c["value"] for c in il["null"]["ab"]) < 0.16
    )
    ratios = [w["ratio"] for w in il["worlds"]]
    assert ratios[0] > 1.3 and ratios[-1] > ratios[0]  # the advantage grows with visitor heterogeneity


def test_the_sample_ratio_alarm(results):
    srm = results["srm"]
    at = srm["grid"].index(20_000)
    assert srm["detect"]["0.52"][at]["value"] > 0.95 and srm["detect"]["0.50"][at]["value"] < 0.004
    assert all(c["value"] < 0.004 for c in srm["detect"]["0.50"])
    off = [c["value"] for c in srm["detect"]["0.52"]]
    assert off[0] < 0.05 and off[-1] == 1.0  # needs traffic to see it, and then always does
    b = srm["bucketing"]
    assert not b["fair"]["mismatch"] and b["independence_p"] > 0.001
    assert b["broken"]["mismatch"] and 0.47 < b["broken_share"] < 0.485


def test_position_bias_demo(results):
    pb = results["position_bias"]
    assert pb["max_abs_error"] < 0.08 and pb["naive_max_abs_error"] > 0.1
    assert pb["covered"] >= pb["k"] - 2 and pb["eta_fit"] == pytest.approx(pb["eta_true"], abs=0.25)
    assert pb["designated"] / pb["impressions"] == pytest.approx(pb["rate"], abs=0.01)


def test_position_model_demo(results):
    """At this scale the regression has 25 rounds and is not converged; the order of the methods
    already holds."""
    pm = results["position_model"]
    by_key = {lg["key"]: lg for lg in pm["logging"]}
    assert list(by_key) == ["greedy", "store", "shuffled"] and by_key["greedy"]["explore"] is None
    assert by_key["store"]["explore"] == {
        "temperature": 1.2,
        "epsilon": 0.02,
        "pool": 60,
        "pool_per_slot": 4.0,
    }
    for key in ("greedy", "store"):
        err = by_key[key]["max_abs_error"]
        assert err["by_features"] < err["by_item"] - 0.01 < err["naive"]
        rel = by_key[key]["relevance_by_position"]
        assert rel[0] > rel[-1] + 0.2  # the confounding is there
    flat = by_key["shuffled"]
    assert max(flat["max_abs_error"][m] for m in ("naive", "by_item", "by_features")) < 0.04
    assert abs(flat["relevance_by_position"][0] - flat["relevance_by_position"][-1]) < 0.02
    store = by_key["store"]
    assert store["quality_only"]["max_abs_error"] > store["max_abs_error"]["by_features"] + 0.015
    assert store["plain_impressions"] + store["designated"] == pm["impressions"]
    assert all(lg["curves"][m][0] == 1.0 for lg in pm["logging"] for m in lg["curves"])


def test_the_lab_document_is_well_formed_and_labelled_simulated(results, tmp_path):
    doc = labdoc.build_document(results)
    assert doc["kind"] == "experiments" and doc["generated_at"].endswith("Z")
    data = doc["data"]
    assert {"label": SIMULATED_LABEL, "tone": "warning"} in data["badges"]
    assert data["title"] and data["summary"] and all(b["tone"] in TONES for b in data["badges"])
    ids = [s["id"] for s in data["sections"]]
    assert ids == [
        "overview", "aa", "peeking", "interleaving", "srm", "position_bias", "position_model", "method",
    ]  # fmt: skip
    kinds = set()
    for sec in data["sections"]:
        assert sec["title"] and sec["text"] and sec["blocks"]
        assert "**" not in sec["text"] and "`" not in sec["text"]  # the format is markdown-free prose
        for block in sec["blocks"]:
            kinds.add(block["type"])
            assert BLOCK_FIELDS[block["type"]] <= set(block), block["type"]
            if block["type"] == "line":
                for s in block["series"]:
                    assert s["points"] and all(len(p) == 2 for p in s["points"])
                    assert all(len(b) == 3 and b[1] <= b[2] for b in s.get("band", []))
            if block["type"] == "table":
                keys = {c["key"] for c in block["columns"]}
                assert block["rows"] and all(keys <= set(row) for row in block["rows"])
            if block["type"] in ("note", "cards"):
                tones = (
                    [block.get("tone")]
                    if block["type"] == "note"
                    else [c.get("tone") for c in block["items"]]
                )
                assert all(t is None or t in TONES for t in tones)
    assert kinds == {"cards", "table", "line", "note", "kv", "code"}
    assert any(
        "band" in s
        for sec in data["sections"]
        for b in sec["blocks"]
        if b["type"] == "line"
        for s in b["series"]
    )
    path = labdoc.write_document(doc, tmp_path)
    assert path == tmp_path / "experiments.json"
    text = path.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text and "\r" not in text
    assert json.loads(text)["data"]["sections"][0]["id"] == "overview"
    # a document that lost its badge is refused: a simulated number may not reach the Lab unlabelled
    doc["data"]["badges"] = [b for b in data["badges"] if b["label"] != SIMULATED_LABEL]
    with pytest.raises(ValueError, match="Simulated data"):
        labdoc.write_document(doc, tmp_path)


def test_cli_validate_assign_and_demo(tmp_path):
    runner = CliRunner()
    res = runner.invoke(app, ["validate"])
    assert res.exit_code == 0, res.output
    assert "aa_home_trending" in res.output and "position swap: on" in res.output
    res = runner.invoke(app, ["assign", "aa_home_trending", "--visitor", "abc", "--n", "4000"])
    assert res.exit_code == 0 and "abc: " in res.output and "mismatch = False" in res.output
    assert runner.invoke(app, ["assign", "no_such_experiment"]).exit_code != 0
    res = runner.invoke(app, ["demo", "--scale", "0.02", "--seed", "3", "--out", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert "SIMULATED DATA" in res.output and (tmp_path / "experiments.json").is_file()
