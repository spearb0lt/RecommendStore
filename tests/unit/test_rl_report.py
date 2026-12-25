"""The study helpers (intervals over seeds, ranking flips) and the Lab documents built from results.

Everything here runs on a small synthetic world and writes to a temporary folder. SIMULATED DATA.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from reco.rl import experiments as ex
from reco.rl import report
from reco.sim import SIMULATED_LABEL
from reco.sim.world import World


def _cell(value: float, half: float, n: int = 3) -> dict[str, float]:
    return {"value": value, "ci_low": value - half, "ci_high": value + half, "n_seeds": n}


def test_t_interval_matches_the_textbook_value():
    out = ex.t_interval([1.0, 2.0, 3.0])
    # t(0.975, 2 degrees of freedom) = 4.302653; s = 1; n = 3
    half = 4.302653 / math.sqrt(3.0)
    assert out["value"] == pytest.approx(2.0)
    assert out["ci_low"] == pytest.approx(2.0 - half, abs=1e-5)
    assert out["ci_high"] == pytest.approx(2.0 + half, abs=1e-5)
    one = ex.t_interval([0.7])
    assert one["ci_low"] == one["ci_high"] == one["value"] == pytest.approx(0.7)


def test_rank_flips_reports_clear_swaps_and_ignores_noise():
    study = {
        "summary": {
            "base": {
                "a": {"v": _cell(1.0, 0.05)},
                "b": {"v": _cell(0.5, 0.05)},
                "c": {"v": _cell(0.48, 0.05)},
            },
            # a and b swap with room to spare; b and c swap inside their intervals
            "other": {
                "a": {"v": _cell(0.3, 0.05)},
                "b": {"v": _cell(0.6, 0.05)},
                "c": {"v": _cell(0.62, 0.05)},
            },
        }
    }
    flips = ex.rank_flips(study, "v")
    assert flips["reference_ranking"] == ["a", "b", "c"]
    assert flips["variants"]["base"] == {
        "ranking": ["a", "b", "c"],
        "same_order": True,
        "same_winner": True,
        "clear_flips": [],
    }
    other = flips["variants"]["other"]
    assert other["ranking"] == ["c", "b", "a"] and not other["same_winner"]
    assert sorted(other["clear_flips"]) == [["a", "b"], ["a", "c"]]  # b against c is noise

    # one seed has no interval, so nothing may be called a clear flip
    for table in study["summary"].values():
        for row in table.values():
            row["v"]["n_seeds"] = 1
    assert ex.rank_flips(study, "v")["variants"]["other"]["clear_flips"] == []


def _finite(node) -> bool:
    if isinstance(node, dict):
        return all(_finite(v) for v in node.values())
    if isinstance(node, list):
        return all(_finite(v) for v in node)
    return not (isinstance(node, float) and not math.isfinite(node))


def _check_doc(path, kind: str) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["kind"] == kind
    data = doc["data"]
    assert data["badges"][0] == {"label": SIMULATED_LABEL, "tone": "warning"}
    assert data["summary"] and _finite(doc)
    for section in data["sections"]:
        assert section["id"] and section["title"]
        for block in section["blocks"]:
            if block["type"] == "table":
                keys = {c["key"] for c in block["columns"]}
                assert block["rows"], f"empty table in {section['id']}"
                assert all(set(row) <= keys for row in block["rows"]), section["id"]
    return data


@pytest.fixture(scope="module")
def small_world() -> World:
    return World.synthetic(n_items=200, n_histories=600, seed=0)


def test_rl_document_is_built_from_small_studies_and_labelled(small_world, tmp_path):
    variants, seeds = ("base", "noisy_taste"), (0, 1)
    r1 = ex.r1_study(
        small_world, variants, seeds, out_dir=tmp_path, n_log=3000, n_truth=3000, m=10, k=3, steps=40
    )
    assert (tmp_path / "r1.json").is_file() and r1["simulated"] is True
    cell = r1["cells"][0]["policies"]
    assert set(cell) == {"logging", "uniform", "popular", "category", "ips", "snips", "dr", "topk"}
    # every estimate of a learned policy comes with its effective sample size and whether it covers the truth
    assert {"ess_share", "covers_truth", "error"} <= set(cell["ips"]["ope_one_slot"]["dr"])
    assert r1["ope_summary"]["ope_one_slot:ips"]["n"] == 4 * len(variants) * len(seeds)

    for logging in ("broad", "narrow"):
        r3 = ex.r3_study(
            small_world,
            variants if logging == "broad" else ("base",),
            seeds,
            logging=logging,
            out_dir=tmp_path,
            n_episodes=300,
            n_truth=300,
            m=8,
            horizon=5,
            steps=40,
            alphas=(1.0,),
        )
        row = r3["cells"][0]["policies"]
        assert set(row) == {"logging", "uniform", "bc", "bc_greedy", "dqn", "cql_1", "bcq"}
        assert set(row["dqn"]["estimates"]) == {"fqe", "pdis", "wpdis", "dr"}
        assert "own_value" in row["dqn"] and "own_value" not in row["bc"]
        # the logged return and PDIS of the logging policy are the same number by construction
        assert 0.0 <= row["logging"]["ess_share"] <= 1.0 + 1e-9
        assert np.isclose(row["logging"]["ess_share"], 1.0)

    path = report.build_rl(out_dir=tmp_path / "lab", results_dir=tmp_path)
    data = _check_doc(path, "rl")
    ids = [s["id"] for s in data["sections"]]
    for needed in (
        "r1",
        "r1_ope",
        "r1_robust",
        "r3_broad",
        "r3_broad_robust",
        "r3_narrow",
        "r3_estimators",
        "r4",
    ):
        assert needed in ids, needed
    assert "Not built" in next(s for s in data["sections"] if s["id"] == "r4")["text"]


def test_documents_are_not_written_without_results(tmp_path):
    assert report.build_rl(out_dir=tmp_path, results_dir=tmp_path) is None
    assert report.build_presets(out_dir=tmp_path, results_dir=tmp_path) is None
    assert not list(tmp_path.iterdir())


@pytest.mark.train
def test_presets_document_is_built_from_a_small_study_and_labelled(small_world, tmp_path):
    study = ex.r2_study(
        small_world,
        ("base", "cascade"),
        (0, 1),
        out_dir=tmp_path,
        n_sessions=2500,
        n_eval=400,
        epochs=2,
        presets=("engagement", "revenue", "constrained"),
        diversity_floor=0.5,
        device="cpu",
        isolate=False,  # one Python process; the worker path has its own test in test_rl_sqn.py
    )
    assert study["simulated"] is True
    row = study["summary"]["base"]
    assert {"engagement", "revenue", "constrained", "supervised", "category", "popular", "logging"} <= set(
        row
    )
    # the exported model is the one that was measured: PyTorch and ONNX Runtime agree
    for cell in study["cells"]:
        for name in ("engagement", "revenue", "constrained", "supervised"):
            assert cell["policies"][name]["training"]["parity_max_abs_diff"] < 1e-3
    path = report.build_presets(out_dir=tmp_path / "lab", results_dir=tmp_path)
    data = _check_doc(path, "presets")
    ids = [s["id"] for s in data["sections"]]
    for needed in (
        "what",
        "panel",
        "outcomes",
        "differ",
        "ratio",
        "constrained",
        "guardrails",
        "robustness",
        "benchmark",
    ):
        assert needed in ids, needed
    panel = next(s for s in data["sections"] if s["id"] == "panel")["blocks"][0]
    assert {c["key"] for c in panel["columns"]} >= {
        "purchase_hr10",
        "purchase_ndcg10",
        "click_ndcg10",
        "coverage",
        "diversity",
        "popularity_rank",
        "price",
    }
    # what was not run says so: no ratio sweep and no benchmark result in this folder, no real-data badge
    assert "NOT RUN" in next(s for s in data["sections"] if s["id"] == "ratio")["text"]
    assert "Not run yet" in next(s for s in data["sections"] if s["id"] == "benchmark")["text"]
    assert [b["label"] for b in data["badges"]] == [SIMULATED_LABEL]


def test_everything_but_the_trainer_imports_without_torch():
    """The serving path never imports PyTorch: only `reco.rl.sqn` and `reco.rl.sqn_job` may."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "import reco.rl, reco.rl.cli, reco.rl.experiments, reco.rl.report, reco.rl.jobs, reco.rl.benchmark\n"
        "import reco.rl.offline, reco.rl.qmodels, reco.rl.seq_ope, reco.rl.policy_gradient, reco.rl.rewards\n"
        "import reco.rl.sessions, reco.rl.preset_eval, reco.rl.worlds\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
