"""The promotion gate: each rule's three states, the verdict, the thresholds file, the command."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from reco.ops import gate as g
from reco.serving.policy import load_policies


def row(
    model: str, ndcg: float, low: float | None, coverage: float, seconds: float = 20.0, n_users: int = 50_000
):
    return {
        "model": model,
        "family": "test",
        "split": "test",
        "n_users": n_users,
        "seconds": seconds,
        "metrics": {
            "ndcg@10": {"value": ndcg, "ci_low": low, "ci_high": None if low is None else 2 * ndcg - low},
            "coverage@10": {"value": coverage, "ci_low": None, "ci_high": None},
        },
    }


POPULAR = row("popular", 0.0040, 0.0036, 0.0003)
CHAMPION = row("rp3beta", 0.0081, 0.0076, 0.60)
MEASURED = {"serving_p95_ms": 12.0, "resident_mb": 380.0}


def test_a_candidate_that_clears_every_rule_passes():
    cand = row("new", 0.0100, 0.0095, 0.55)
    verdict = g.evaluate(cand, POPULAR, CHAMPION, g.GateConfig(), artifact_mb=30.0, measured=MEASURED)
    assert verdict.verdict == g.PASS and verdict.passed
    assert [r.state for r in verdict.rules] == [g.PASS] * 6
    accuracy = verdict.rules[0]
    assert "lower bound" in accuracy.detail  # says the interval was used
    assert accuracy.value == pytest.approx(0.0095) and accuracy.threshold == pytest.approx(0.0044)


def test_the_interval_decides_when_there_is_one_and_the_point_estimate_when_there_is_not():
    cfg = g.GateConfig(min_relative_lift=0.10)
    # the point estimate clears 0.0044, its lower bound does not
    wide = row("wide", 0.0046, 0.0040, 0.55)
    verdict = g.evaluate(wide, POPULAR, CHAMPION, cfg, artifact_mb=1.0, measured=MEASURED)
    assert verdict.rules[0].state == g.FAIL and verdict.verdict == g.FAIL
    # the same row without an interval is judged on the point estimate, and the line says so
    bare = row("bare", 0.0046, None, 0.55)
    rule = g.evaluate(bare, POPULAR, CHAMPION, cfg, artifact_mb=1.0, measured=MEASURED).rules[0]
    assert rule.state == g.PASS and "point estimate" in rule.detail and "no interval" in rule.detail
    # and so is any row when the config turns the interval off
    off = g.GateConfig(min_relative_lift=0.10, use_interval=False)
    assert (
        g.evaluate(wide, POPULAR, CHAMPION, off, artifact_mb=1.0, measured=MEASURED).rules[0].state == g.PASS
    )


def test_the_baseline_cannot_pass_against_itself():
    verdict = g.evaluate(POPULAR, POPULAR, CHAMPION, g.GateConfig(min_relative_lift=0.0))
    assert verdict.rules[0].state == g.FAIL and "baseline itself" in verdict.rules[0].detail


def test_coverage_may_drop_by_the_threshold_and_no_further():
    cfg = g.GateConfig(max_coverage_drop=0.20)
    kept = g.evaluate(row("a", 0.01, 0.0095, 0.48), POPULAR, CHAMPION, cfg).rules[1]
    lost = g.evaluate(row("b", 0.01, 0.0095, 0.47), POPULAR, CHAMPION, cfg).rules[1]
    assert kept.state == g.PASS and lost.state == g.FAIL
    assert lost.threshold == pytest.approx(0.48) and "rp3beta" in lost.detail
    # the champion's own model is not compared with itself
    own = g.evaluate(CHAMPION, POPULAR, CHAMPION, cfg).rules[1]
    assert own.state == g.PASS and "own model" in own.detail


def test_what_is_not_stored_is_not_checked_and_never_counts_as_a_pass():
    cand = row("new", 0.0100, 0.0095, 0.55)
    verdict = g.evaluate(cand, POPULAR, CHAMPION, g.GateConfig(), artifact_mb=30.0)  # no serving measurement
    by_rule = {r.rule: r for r in verdict.rules}
    assert by_rule["latency: serving p95"].state == g.NOT_CHECKED
    assert by_rule["memory: resident, serving process"].state == g.NOT_CHECKED
    assert "--measure" in by_rule["latency: serving p95"].detail
    assert verdict.verdict == g.INCOMPLETE and not verdict.passed  # nothing failed, and still not a pass
    # no baseline row, no champion, no artifact: three more unchecked rules
    bare = g.evaluate(cand, None, None, g.GateConfig())
    assert [r.state for r in bare.rules].count(g.NOT_CHECKED) == 5 and bare.verdict == g.INCOMPLETE
    # a failure outranks an unchecked rule
    slow = g.evaluate(cand, POPULAR, CHAMPION, g.GateConfig(), artifact_mb=900.0)
    assert slow.verdict == g.FAIL
    # a model that was never evaluated
    assert g.missing_row("ghost").verdict == g.INCOMPLETE


def test_budgets_read_the_numbers_the_rows_and_measurements_carry():
    cfg = g.GateConfig(
        max_eval_ms_per_user=1.0, max_serving_p95_ms=150, max_artifact_mb=200, max_resident_mb=450
    )
    cand = row("new", 0.01, 0.0095, 0.55, seconds=100.0, n_users=50_000)  # 2 ms per user
    verdict = g.evaluate(
        cand,
        POPULAR,
        CHAMPION,
        cfg,
        artifact_mb=250.0,
        measured={"serving_p95_ms": 151.0, "resident_mb": 449.0},
    )
    got = [(r.state, r.value) for r in verdict.rules[2:]]
    assert got == [(g.FAIL, 2.0), (g.FAIL, 151.0), (g.FAIL, 250.0), (g.PASS, 449.0)]
    # a budget set to null is listed as not checked, not silently dropped
    none = g.GateConfig(max_eval_ms_per_user=None)
    rule = g.evaluate(cand, POPULAR, CHAMPION, none, artifact_mb=1.0, measured=MEASURED).rules[2]
    assert rule.state == g.NOT_CHECKED and "no budget" in rule.detail


def test_rows_scored_on_different_samples_are_flagged():
    cand = row("new", 0.01, 0.0095, 0.55, n_users=20_000)
    verdict = g.evaluate(cand, POPULAR, CHAMPION, g.GateConfig())
    assert "different samples" in verdict.rules[0].detail and "different samples" in verdict.rules[1].detail


def test_the_thresholds_file_is_validated():
    cfg = g.parse_config(
        {
            "baseline": "trending",
            "accuracy": {"min_relative_lift": 0.25, "use_interval": False},
            "coverage": {"max_relative_drop": 0.5},
            "champion": {"model": "ease"},
            "latency": {"max_serving_p95_ms": None},
            "memory": {"max_artifact_mb": 64},
        }
    )
    assert (cfg.baseline, cfg.min_relative_lift, cfg.use_interval, cfg.max_coverage_drop) == (
        "trending",
        0.25,
        False,
        0.5,
    )
    assert cfg.champion_model == "ease" and cfg.champion_surface is None
    assert cfg.max_serving_p95_ms is None and cfg.max_artifact_mb == 64
    for bad in (
        {"accuracy": {"lift": 0.1}},
        {"coverage": {"max_relative_drop": 1.5}},
        {"memory": {"max_artifact_mb": 0}},
        {"thresholds": {}},
        {"latency": 5},
    ):
        with pytest.raises(ValueError):
            g.parse_config(bad)
    shipped = g.load_config()  # configs/gate.yaml parses and names a real baseline
    assert shipped.baseline == "popular" and 0 < shipped.min_relative_lift < 1


def test_the_champion_of_a_surface_is_the_first_retriever_of_its_default_policy():
    book = load_policies()
    model, how = g.champion_model(g.GateConfig(), book)
    default = book.get(book.default_for("home_for_you"))
    assert model == default.retrievers[0].model and default.id in how
    model, _ = g.champion_model(g.GateConfig(), book, surface="pdp_similar")
    assert model == book.get(book.default_for("pdp_similar")).retrievers[0].model
    assert g.champion_model(g.GateConfig(champion_model="ease", champion_surface=None), book)[0] == "ease"
    assert g.champion_model(g.GateConfig(champion_surface=None), book)[0] is None


@pytest.fixture()
def stored(tmp_path, monkeypatch):
    """A small artifacts tree: three test rows, one saved model, one serving measurement."""
    eval_dir, model_dir, measured_dir = tmp_path / "eval", tmp_path / "models", tmp_path / "measured"
    for d in (eval_dir, model_dir / "good", measured_dir):
        d.mkdir(parents=True)
    for r in (POPULAR, CHAMPION, row("good", 0.010, 0.0095, 0.55), row("narrow", 0.010, 0.0095, 0.05)):
        (eval_dir / f"{r['model']}.json").write_text(json.dumps(r), encoding="utf-8", newline="\n")
    (eval_dir / "broken.json").write_text("{not json", encoding="utf-8", newline="\n")
    (model_dir / "good" / "model.json").write_text("x" * 2_000_000, encoding="utf-8", newline="\n")
    (measured_dir / "good.json").write_text(json.dumps(MEASURED), encoding="utf-8", newline="\n")
    monkeypatch.setattr(g, "EVAL_DIR", eval_dir)
    monkeypatch.setattr(g, "MODEL_DIR", model_dir)
    monkeypatch.setattr(g, "MEASURED_DIR", measured_dir)
    return tmp_path


def test_the_gate_reads_rows_artifacts_and_measurements_from_disk(stored):
    rows = g.load_rows()
    assert sorted(rows) == ["good", "narrow", "popular", "rp3beta"]  # the unreadable file is skipped
    assert g.artifact_mb("good") == pytest.approx(2.0) and g.artifact_mb("narrow") is None
    cfg = g.GateConfig()
    good = g.check("good", rows, cfg, "rp3beta")
    assert good.verdict == g.PASS
    narrow = g.check("narrow", rows, cfg, "rp3beta")
    assert narrow.verdict == g.FAIL and narrow.rules[1].state == g.FAIL
    assert narrow.rules[4].state == g.NOT_CHECKED  # no saved artifact
    assert g.check("ghost", rows, cfg, "rp3beta").verdict == g.INCOMPLETE
    text = g.format_table(narrow)
    assert text.splitlines()[0] == "narrow: FAIL" and "not checked" in text


def test_the_lab_document_lists_every_model_with_its_verdict(stored):
    rows = g.load_rows()
    cfg = g.GateConfig()
    verdicts = [g.check(name, rows, cfg, "rp3beta") for name in sorted(rows)]
    doc = g.lab_document(verdicts, rows, cfg, "rp3beta", "named in a test", "v1")
    assert doc["kind"] == "gate" and doc["generated_at"]
    data = doc["data"]
    overview = data["sections"][0]["blocks"][1]["rows"]
    assert {r["model"]: r["verdict"] for r in overview} == {
        "good": "pass", "narrow": "fail", "popular": "fail", "rp3beta": "incomplete",
    }  # fmt: skip
    assert [r["model"] for r in overview][:2] == ["good", "narrow"]  # best NDCG first
    lines = data["sections"][1]["blocks"][0]["rows"]
    assert len(lines) == 4 * 6 and {r["state"] for r in lines} == {"pass", "fail", "not checked"}
    cards = {c["label"]: c["value"] for c in data["sections"][0]["blocks"][0]["items"]}
    assert cards == {"Pass": "1", "Fail": "2", "Incomplete": "1"}
    json.dumps(doc, allow_nan=False)


def test_the_command_exits_non_zero_unless_the_gate_passes(stored, monkeypatch):
    from reco.ops import cli

    monkeypatch.setattr(
        g, "load_config", lambda path=None: g.GateConfig(champion_model="rp3beta", champion_surface=None)
    )
    runner = CliRunner()
    passed = runner.invoke(cli.app, ["gate", "--model", "good"])
    assert passed.exit_code == 0 and "good: PASS" in passed.output
    failed = runner.invoke(cli.app, ["gate", "--model", "narrow"])
    assert failed.exit_code == 1 and "narrow: FAIL" in failed.output and "coverage" in failed.output
    unchecked = runner.invoke(cli.app, ["gate", "--model", "rp3beta"])  # no saved artifact, no measurement
    assert unchecked.exit_code == 2 and "INCOMPLETE" in unchecked.output
    assert runner.invoke(cli.app, ["gate", "--model", "rp3beta", "--allow-unchecked"]).exit_code == 0
    assert runner.invoke(cli.app, ["gate", "--model", "narrow", "--allow-unchecked"]).exit_code == 1
    against = runner.invoke(cli.app, ["gate", "--model", "narrow", "--against", "none"])
    assert against.exit_code == 2  # coverage is then not checked, which is not a pass either
