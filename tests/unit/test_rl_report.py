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
    assert "not run yet" in next(s for s in data["sections"] if s["id"] == "r4")["text"]


@pytest.mark.train
def test_r4_study_reads_next_to_r3_and_fills_its_sections(small_world, tmp_path):
    """SIMULATED DATA. The Decision Transformer's cell uses the log of the R3 cell with the same seed."""
    variants, seeds = ("base", "noisy_taste"), (0, 1)
    kw = dict(n_episodes=300, n_truth=300, m=8, horizon=5, steps=40)
    r3 = ex.r3_study(small_world, variants, seeds, out_dir=tmp_path, alphas=(1.0,), **kw)
    r4 = ex.r4_study(
        small_world, variants, seeds, out_dir=tmp_path, dt_steps=40, d=16, targets=(0.0, 0.5, 1.0), **kw
    )
    assert (tmp_path / "r4_broad.json").is_file() and r4["simulated"] is True
    for mine, theirs in zip(r4["cells"], r3["cells"], strict=True):
        assert (mine["variant"], mine["seed"]) == (theirs["variant"], theirs["seed"])
        for key in ("episodes", "transitions", "logged_return"):
            assert mine["log"][key] == theirs["log"][key]  # the same log
        # the same behaviour cloner and the same rollout seed: the same true return
        assert mine["policies"]["bc"]["true"] == theirs["policies"]["bc"]["true"]
        assert mine["policies"]["logging"]["true"] == theirs["policies"]["logging"]["true"]
    row = r4["cells"][0]["policies"]
    assert list(row) == [
        "logging", "bc", "bc_top10", "bc_top25", "dt_bc", "dt_0", "dt_50", "dt_100", "dt_0_greedy", "dt_100_greedy",
    ]  # fmt: skip
    best = r4["cells"][0]["log"]["best_return"]
    assert row["dt_50"]["asked"]["value"] == 0.5 * best and row["dt_100_greedy"]["asked"]["value"] == best
    assert row["dt_0"]["moved"]["value"] == 0.0 and row["dt_0_greedy"]["moved"]["value"] == 0.0
    assert 0.0 <= row["dt_100"]["moved"]["value"] <= 1.0
    assert "asked" not in row["dt_bc"] and set(row["dt_100"]["estimates"]) == {"pdis", "wpdis"}
    assert np.isclose(row["logging"]["ess_share"], 1.0)
    top = r4["cells"][0]["log"]["top"]
    assert top["bc_top10"]["sessions"] <= top["bc_top25"]["sessions"] <= 300
    track = r4["tracking"]["base"]
    assert [t["policy"] for t in track] == ["dt_0", "dt_50", "dt_100"]
    assert r4["estimator_summary"]["dt_100:pdis"]["n"] == len(variants) * len(seeds)

    path = report.build_rl(out_dir=tmp_path / "lab", results_dir=tmp_path)
    data = _check_doc(path, "rl")
    by_id = {s["id"]: s for s in data["sections"]}
    assert "asked for" in data["summary"] or "R4" in json.dumps(data)[:20000]
    table = next(b for b in by_id["r4"]["blocks"] if b["type"] == "table")
    labels = [r["policy"] for r in table["rows"]]
    assert (
        "Decision Transformer, asked 0.5 x best" in labels
        and "Behaviour cloning, best 10% of steps" in labels
    )
    assert "Decision Transformer, asked 1 x best, greedy" in labels
    line = next(b for b in by_id["r4_tracking"]["blocks"] if b["type"] == "line")
    assert [s["name"] for s in line["series"]] == ["Base", "Noisier taste"]
    assert all(len(s["points"]) == 3 and len(s["band"]) == 3 for s in line["series"])
    # the explanation under the chart is made of measured numbers: the spread of one session's return
    # under the logging policy (from the standard error of its value) and R3's best gain on the same log
    sd = np.mean([c["policies"]["logging"]["true"]["se"] for c in r4["cells"] if c["variant"] == "base"])
    text = by_id["r4_tracking"]["text"]
    assert f"standard deviation of {sd * 300**0.5:.2f} clicks" in text
    assert "the best policy R3 found on the same log" in text and "total variation" in text
    assert "r4_narrow" not in by_id

    ex.r4_study(
        small_world, ("base",), (0,), logging="narrow", out_dir=tmp_path, dt_steps=40, d=16,
        targets=(0.0, 1.0), **kw,
    )  # fmt: skip
    data = _check_doc(report.build_rl(out_dir=tmp_path / "lab", results_dir=tmp_path), "rl")
    narrow = next(s for s in data["sections"] if s["id"] == "r4_narrow")
    rows = next(b for b in narrow["blocks"] if b["type"] == "table")["rows"]
    assert "Decision Transformer, asked 1 x best" in [r["policy"] for r in rows]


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


def _preset_study(n_items: int, revenue: dict[str, float], half: float = 0.01) -> dict:
    table = {
        name: {
            "sim_revenue": _cell(value, half),
            "sim_purchases": _cell(value / 10.0, half / 10.0),
            "price": _cell(30.0, 1.0),
        }
        for name, value in revenue.items()
    }
    return {
        "variants": ["base"],
        "seeds": [0, 1, 2],
        "summary": {"base": table},
        "world": {"n_items": n_items, "subset_of_items": None},
    }


def test_scale_section_compares_the_order_of_the_presets_and_not_their_levels():
    full = _preset_study(48000, {"engagement": 1.0, "revenue": 1.5, "supervised": 0.9})
    names = ["engagement", "revenue", "supervised"]
    # the same order on the small catalog, at other levels
    agree = report._scale_section(
        full, _preset_study(3000, {"engagement": 3.0, "revenue": 4.0, "supervised": 2.0}), names
    )
    assert "names the same best preset by all 3 measures" in agree["text"]
    assert "48,000 items" in agree["text"] and "3,000 items" in agree["text"]
    orders, levels = agree["blocks"]
    assert [r["by"] for r in orders["rows"]] == [
        "revenue per session",
        "purchases per session",
        "mean price of the lists",
    ]  # clicks per session is in neither run and is left out
    assert orders["rows"][0]["full"] == "revenue > engagement > supervised"
    assert orders["rows"][0]["same_winner"] == "yes" and orders["rows"][0]["clear_flips"] == "none"
    assert (
        levels["rows"][1]["revenue_full"]["value"] == 1.5
        and levels["rows"][1]["revenue_small"]["value"] == 4.0
    )

    # another best preset on the small catalog, far outside the intervals
    differ = report._scale_section(
        full, _preset_study(3000, {"engagement": 5.0, "revenue": 4.0, "supervised": 2.0}), names
    )
    assert "did not tell the same story" in differ["text"]
    assert "the best preset differs by 2 of 3 measures" in differ["text"]
    assert "engagement vs revenue by revenue per session" in differ["text"]
    assert differ["blocks"][0]["rows"][0]["same_winner"] == "NO"

    # a swap inside overlapping intervals is a changed order, not a clear swap
    noisy = report._scale_section(
        full, _preset_study(3000, {"engagement": 4.005, "revenue": 4.0, "supervised": 2.0}, half=0.5), names
    )
    assert noisy["blocks"][0]["rows"][0]["same_winner"] == "NO"
    assert noisy["blocks"][0]["rows"][0]["clear_flips"] == "none"
    assert "pairs that swap clearly" not in noisy["text"]


def test_benchmark_section_compares_models_inside_each_seed():
    """Real data. Two models are compared on the same test split only inside a seed, and the section
    says when the model chosen for GRU-SAC is from before its Q-weighting began."""
    from reco.rl import benchmark

    keys = [f"{kind}_{m}{k}" for kind in ("purchase", "click") for m in ("hr", "ndcg") for k in (5, 10, 20)]
    level = {"GRU": 0.50, "GRU-SQN": 0.52, "GRU-SAC": 0.45, "GRU4Rec": 0.70}
    per_seed = []
    for seed, shift in enumerate((0.00, 0.04, -0.03)):  # the split moves every model of a seed together
        models = {}
        for name, base in level.items():
            wobble = 0.002 * seed if name == "GRU-SQN" else 0.0
            models[name] = {key: base + shift + wobble for key in keys}
            models[name]["best_epoch"] = benchmark.SAC_WARMUP_EPOCHS if name == "GRU-SAC" else 9
        per_seed.append({"seed": seed, "models": models})
    counts = {"sequences": 10, "items": 5, "clicks": 40, "purchases": 4}
    bench = {
        "data": {
            "used": counts,
            "filtered": counts,
            "paper_table1": benchmark.PAPER_TABLE1,
            "sampled": False,
        },
        "full_scale": True,
        "seeds": [0, 1, 2],
        "trainer_revision": 2,
        "summary": {
            name: {key: ex.t_interval([s["models"][name][key] for s in per_seed]) for key in keys}
            for name in level
        },
        "per_seed": per_seed,
        "paper_table3": benchmark.PAPER_TABLE3,
        "reassessment_hr20": benchmark.REASSESSMENT_HR20,
    }
    section = report._benchmark_section(bench)
    tables = [b for b in section["blocks"] if b["type"] == "table"]
    assert len(tables) == 2
    pairs = {row["pair"]: row for row in tables[1]["rows"]}
    assert set(pairs) == {
        "GRU-SQN minus GRU",
        "GRU-SAC minus GRU",
        "GRU4Rec minus GRU-SQN",
        "GRU4Rec minus GRU",
    }
    # the split's shift cancels inside a seed: the paired interval is far narrower than either model's own
    sqn = pairs["GRU-SQN minus GRU"]["purchase_hr10"]
    assert sqn["value"] == pytest.approx(0.022, abs=1e-9)
    assert sqn["ci_low"] > 0.015 and sqn["ci_high"] < 0.03
    own = bench["summary"]["GRU-SQN"]["purchase_hr10"]
    assert own["ci_high"] - own["ci_low"] > 10 * (sqn["ci_high"] - sqn["ci_low"])
    assert pairs["GRU-SQN minus GRU"]["ahead"] == "3 of 3"
    assert pairs["GRU-SAC minus GRU"]["ahead"] == "0 of 3"
    assert pairs["GRU-SAC minus GRU"]["purchase_hr10"]["value"] == pytest.approx(-0.05)
    assert "ahead of GRU-SQN by +0.17" in section["text"]
    assert "In 3 of 3 seeds the model chosen on validation is from epoch 4 or earlier" in section["text"]
    # a later best epoch says nothing, and one seed has no paired interval
    for s in per_seed:
        s["models"]["GRU-SAC"]["best_epoch"] = benchmark.SAC_WARMUP_EPOCHS + 3
    assert "before the weighting began" not in report._benchmark_section(bench)["text"]
    bench["per_seed"] = per_seed[:1]
    assert len([b for b in report._benchmark_section(bench)["blocks"] if b["type"] == "table"]) == 1
