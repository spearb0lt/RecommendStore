"""Off-policy evaluation with the catalog as the action space (reco/ope/catalog_scale.py). SIMULATED
DATA. The closed forms are checked against the estimator the rest of the code uses, against the
paper's bias theorem, and against sampled logs."""

from __future__ import annotations

import json

import numpy as np
import pytest
from typer.testing import CliRunner

from reco.ope import catalog_scale as cs
from reco.ope import estimators as est
from reco.sim.world import World


def _policies(rng, contexts, actions):
    pi0 = rng.dirichlet(np.full(actions, 0.6), contexts)
    pi1 = rng.dirichlet(np.full(actions, 0.3), contexts)
    return pi0, pi1, rng.uniform(0.02, 0.6, (contexts, actions))


def test_group_sums_and_means():
    g = cs._Groups.of(np.array([7, 3, 7, 9, 3]))
    assert g.n_groups == 3
    pi = np.array([[0.1, 0.2, 0.3, 0.15, 0.25]])
    assert g.marginal(pi) == pytest.approx(np.array([[0.4, 0.45, 0.4, 0.15, 0.45]]))
    assert g.mean(pi) == pytest.approx(np.array([[0.2, 0.225, 0.2, 0.15, 0.225]]))


def test_marginal_weights_are_the_weights_of_the_mips_estimator():
    rng = np.random.default_rng(0)
    pi0, pi1, q = _policies(rng, 400, 30)
    codes = rng.integers(0, 6, 30)
    action = np.array([rng.choice(30, p=p) for p in pi0])
    reward = (rng.random(400) < q[np.arange(400), action]).astype(float)
    w = cs.marginal_weights(pi1, pi0, cs._Groups.of(codes))
    assert (w[np.arange(400), action] * reward).mean() == pytest.approx(
        est.mips(reward, action, pi1, pi0, codes).value, abs=1e-12
    )
    # a code the logging policy never shows gets weight zero, not a division by zero
    pi0[:, codes == 2] = 0.0
    w = cs.marginal_weights(pi1, pi0, cs._Groups.of(codes))
    assert np.isfinite(w).all() and (w[:, codes == 2] == 0).all()


def test_the_exact_bias_is_theorem_3_5_of_the_paper():
    """Bias = E_{x, e ~ pi_0}[ sum_{a<b} pi_0(a|x,e) pi_0(b|x,e) (q(x,a) - q(x,b)) (w(x,b) - w(x,a)) ]."""
    rng = np.random.default_rng(1)
    pi0, pi1, q = _policies(rng, 50, 12)
    codes = np.array([0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3])
    w_e = cs.marginal_weights(pi1, pi0, cs._Groups.of(codes))
    exact = float(((pi0 * w_e * q).sum(axis=1) - (pi1 * q).sum(axis=1)).mean())
    w = pi1 / pi0
    theorem = 0.0
    for x in range(50):
        for e in range(4):
            inside = np.flatnonzero(codes == e)
            p_e = pi0[x, inside].sum()
            cond = pi0[x, inside] / p_e
            for i, a in enumerate(inside):
                for j in range(i + 1, len(inside)):
                    b = inside[j]
                    theorem += p_e * cond[i] * cond[j] * (q[x, a] - q[x, b]) * (w[x, b] - w[x, a])
    assert exact == pytest.approx(theorem / 50, abs=1e-12) and abs(exact) > 1e-4


@pytest.fixture(scope="module")
def world():
    return World.synthetic(n_items=300, seed=3)


@pytest.fixture(scope="module")
def embeddings(world):
    return {
        "one": np.zeros(world.n_items, dtype=np.int64),
        "category": world.item_cat_l1.astype(np.int64),
        "shelf": world.item_cat.astype(np.int64),
        "item": np.arange(world.n_items),
    }


SETUP = cs.Setup(n=4000, reps=150, population=240, chunk=64)


def test_full_support_closed_forms(world, embeddings):
    row = cs.evaluate(world, np.arange(world.n_items), embeddings, SETUP, full_support=True, seed=0)
    e = row["estimators"]
    assert row["pool"] == world.n_items and row["target_mass_outside_support"] == 0.0
    assert row["codes"] == {"one": 1, "category": 8, "shelf": 40, "item": 300}
    assert abs(e["ips"]["bias"]) < 1e-12  # unbiased with common support
    # the item itself as the embedding is IPS; one code for everything is the mean of the log
    for key in ("bias", "sd", "max_weight"):
        assert e["mips:item"][key] == pytest.approx(e["ips"][key], abs=1e-12)
    assert e["mips:one"]["bias"] == pytest.approx(row["logging_value"] - row["truth"], abs=1e-12)
    assert e["mips:one"]["max_weight"] == pytest.approx(1.0)
    # coarser embeddings: smaller weights and less variance (Theorem 3.6 holds without Assumption 3.2)
    assert e["mips:one"]["sd"] < e["mips:category"]["sd"] < e["mips:shelf"]["sd"] < e["ips"]["sd"]
    assert e["mips:category"]["max_weight"] < e["mips:shelf"]["max_weight"] < e["ips"]["max_weight"]
    assert abs(e["mips:category"]["bias"]) > 1e-6  # an item matters beyond its category in this world
    assert e["clipped_ips"]["bias"] < 0 and e["clipped_ips"]["sd"] < e["ips"]["sd"]
    # the sampled logs agree with the closed forms
    for name in ("clipped_ips", "mips:category", "mips:shelf", "mips:one"):
        se = e[name]["sd"] / np.sqrt(SETUP.reps)
        assert e[name]["sampled_bias"] == pytest.approx(e[name]["bias"], abs=5 * se)
        assert e[name]["sampled_sd"] == pytest.approx(e[name]["sd"], rel=0.35)
    assert set(e) == {"logged_mean", "ips", "clipped_ips", "snips", *[f"mips:{k}" for k in embeddings]}
    assert e["logged_mean"]["sampled_mean"] == pytest.approx(row["logging_value"], abs=0.002)


def test_the_reward_is_the_simulators_attraction_of_the_shown_item(world, embeddings):
    """With both policies uniform, the value is the mean attraction over shoppers and actions, whatever
    the order of the actions. (A first version scaled each action by a position weight.)"""
    from reco.explore.sampler import ExploreConfig
    from reco.sim import behavior as bh
    from reco.sim.variants import behavior_for

    uniform = ExploreConfig(temperature=1.0, epsilon=1.0)
    setup = cs.Setup(n=200, reps=4, population=120, chunk=50, logging=uniform, target=uniform)
    actions = np.arange(40, 140)
    row = cs.evaluate(world, actions, embeddings, setup, full_support=True, seed=5)
    users = world.sample_users(120, np.random.default_rng(5 + 1))
    cand = np.broadcast_to(actions, (120, len(actions)))
    q = bh.sigmoid(bh.attraction_logits(world, users, cand, behavior_for(world, "base"), slate=False))
    assert row["truth"] == pytest.approx(q.mean(), rel=1e-9) == pytest.approx(row["logging_value"], rel=1e-9)
    flipped = cs.evaluate(world, actions[::-1].copy(), embeddings, setup, full_support=True, seed=5)
    assert flipped["truth"] == pytest.approx(row["truth"], rel=1e-9)
    assert row["estimators"]["ips"]["max_weight"] == pytest.approx(1.0)


def test_no_bias_when_the_item_acts_through_the_embedding_only(world, embeddings):
    row = cs.evaluate(world, np.arange(world.n_items), embeddings, SETUP, True, 0, mediated="category")
    e = row["estimators"]
    assert row["mediated"] == "category"
    for name in ("ips", "mips:category", "mips:shelf", "mips:item"):  # category or anything finer
        assert abs(e[name]["bias"]) < 1e-12
    assert e["mips:category"]["sd"] < e["mips:shelf"]["sd"] < e["ips"]["sd"]
    assert e["mips:category"]["rmse"] < 0.75 * e["ips"]["rmse"]


def test_the_stores_pool_rule_leaves_most_of_the_target_without_support(world, embeddings):
    row = cs.evaluate(world, np.arange(world.n_items), embeddings, SETUP, full_support=False, seed=0)
    e = row["estimators"]
    assert row["pool"] == 60 and 0.2 < row["target_mass_outside_support"] < 1.0
    assert e["ips"]["bias"] < 0  # the reward of what could not be logged is missing
    assert e["ips"]["max_weight"] < 60  # the weights look healthy, which is the trap
    assert e["snips"]["sampled_bias"] > e["ips"]["sampled_bias"]  # dividing by a weight sum well below n


def test_run_save_load_and_the_command(world, embeddings, tmp_path, monkeypatch):
    setup = cs.Setup(n=500, reps=20, population=60, chunk=64)
    said: list[str] = []
    res = cs.run(world, sizes=(20, 100, 5000), setup=setup, embeddings=embeddings, log=said.append)
    assert (
        [r["n_actions"] for r in res["sizes"]] == [20, 100, 300] == [r["n_actions"] for r in res["control"]]
    )
    assert res["simulated"] and res["mediated"] == "shelf" and res["store_pool"]["pool"] == 60
    assert all(r["mediated"] == "shelf" for r in res["control"]) and res["sizes"][0]["mediated"] is None
    assert res["embeddings"] == {"one": 1, "category": 8, "shelf": 40, "item": 300} and len(said) == 7
    # nested action sets: the same items stay as the set grows
    again = cs.run(world, sizes=(20,), setup=setup, embeddings=embeddings, mediated=None)
    assert again["control"] == [] and again["sizes"][0]["truth"] == res["sizes"][0]["truth"]
    path = cs.save(res, tmp_path / "catalog_scale.json")
    assert cs.load(path) == res and cs.load(tmp_path / "missing.json") is None

    # the Lab section: built from the result alone, and put into an existing page in place
    sec = cs.lab_section(res)
    assert sec["id"] == "catalog_scale" and "**" not in sec["text"] and "`" not in sec["text"]
    kinds = [b["type"] for b in sec["blocks"]]
    assert kinds == ["line", "table", "table", "table", "note"]
    chart = sec["blocks"][0]
    assert chart["log_x"] and [p[0] for p in chart["series"][0]["points"]] == [20.0, 100.0, 300.0]
    assert {s["name"] for s in chart["series"]} >= {"IPS", "SNIPS", "Clipped IPS", "MIPS, category"}
    whole = sec["blocks"][1]["rows"]
    assert whole[0]["estimator"] == "IPS" and abs(whole[0]["bias"]) < 1e-9 and whole[0]["max_weight"] > 1
    assert next(r for r in whole if r["estimator"] == "SNIPS")["max_weight"] is None
    assert sec["blocks"][2]["rows"][-1]["bias"] == pytest.approx(0.0, abs=1e-12)  # the control world
    assert cs.update_lab_document(res, tmp_path) is None  # no page yet
    page = tmp_path / "ope.json"
    page.write_text(
        json.dumps(
            {"kind": "ope", "data": {"sections": [{"id": "single"}, {"id": "obd"}, {"id": "method"}]}}
        ),
        encoding="utf-8",
    )
    for _ in range(2):  # the second time replaces the first
        assert cs.update_lab_document(res, tmp_path) == page
    ids = [x["id"] for x in json.loads(page.read_text(encoding="utf-8"))["data"]["sections"]]
    assert ids == ["single", "catalog_scale", "obd", "method"]

    monkeypatch.setattr("reco.sim.report.get_world", lambda seed=0: world)
    monkeypatch.setattr(cs, "RESULT_PATH", tmp_path / "from_cli.json")
    monkeypatch.setattr(cs, "LAB_DIR", tmp_path)
    out = CliRunner().invoke(_app(), ["catalog-scale", "--n", "400", "--reps", "10", "--population", "40"])
    assert out.exit_code == 0, out.output
    assert "SIMULATED DATA" in out.output and (tmp_path / "from_cli.json").is_file()
    assert "updated" in out.output and "catalog_scale" in page.read_text(encoding="utf-8")


def _app():
    from reco.ope.cli import app

    return app
