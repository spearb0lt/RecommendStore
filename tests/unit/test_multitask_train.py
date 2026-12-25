"""The multi-task network: the three formulas it is built from, what they buy on a planted funnel, and
the exported model. Everything runs on the CPU, on a few tens of thousands of synthetic rows.

Collecting this file imports no torch: `torch` and `T` below load their modules on first use, inside a
test. A `-m "not train"` run therefore never pays for the import (and never fails on it)."""

from __future__ import annotations

import functools
import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from reco.rank import multitask as M
from reco.rank import multitask_metrics as mm
from reco.rank.multitask_data import TEST, TRAIN, VAL, FunnelData, synthetic_funnel
from reco.sim.world import World

pytestmark = pytest.mark.train


class _Lazy:
    """Stands for a module and imports it at the first attribute read (skipping the test when the
    module is not installed)."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._module = None

    def __getattr__(self, attr: str):
        if attr.startswith("_"):  # introspection by the test collector must not trigger the import
            raise AttributeError(attr)
        if self._module is None:
            self._module = pytest.importorskip(self._name)
        return getattr(self._module, attr)


torch = _Lazy("torch")
T = _Lazy("reco.train.multitask")


@functools.cache
def _cpu():
    return T.TrainConfig(epochs=40, batch_size=512, lr=2e-3, patience=6, device="cpu", threads=2)


@functools.cache
def _small():
    return T.NetConfig(emb_dim=6, n_experts=3, expert_dims=(32, 16), tower_dims=(8,))


# --------------------------------------------------------------------------------------
# the building blocks
# --------------------------------------------------------------------------------------


def test_cross_layer_is_the_dcn_v2_formula_and_passes_gradients():
    torch.manual_seed(0)
    layer = T.CrossLayer(5)
    x0, x = torch.randn(7, 5, requires_grad=True), torch.randn(7, 5, requires_grad=True)
    out = layer(x0, x)
    assert out.shape == (7, 5)
    want = x0 * (x @ layer.linear.weight.T + layer.linear.bias) + x  # x0 * (W x + b) + x
    assert torch.allclose(out, want, atol=1e-6)
    out.sum().backward()
    assert x0.grad.abs().sum() > 0 and x.grad.abs().sum() > 0 and layer.linear.weight.grad.abs().sum() > 0
    # W = 0 and b = 0 leave only the residual; b = 1 adds the base layer once
    with torch.no_grad():
        layer.linear.weight.zero_()
        layer.linear.bias.zero_()
        assert torch.equal(layer(x0, x), x)
        layer.linear.bias.fill_(1.0)
        assert torch.allclose(layer(x0, x), x0 + x)
        # one layer on x0 itself yields products of two inputs: with W the swap matrix, x0[0] * x0[1]
        two = T.CrossLayer(2)
        two.linear.weight.copy_(torch.tensor([[0.0, 1.0], [1.0, 0.0]]))
        two.linear.bias.zero_()
        v = torch.tensor([[3.0, 5.0]])
        assert torch.equal(two(v, v), torch.tensor([[3.0 * 5.0 + 3.0, 5.0 * 3.0 + 5.0]]))


def test_gates_are_a_softmax_per_task_and_mix_the_experts():
    torch.manual_seed(0)
    mmoe = T.MMoE(dim_in=9, n_experts=4, expert_dims=(12, 6), n_tasks=3)
    h = torch.randn(11, 9)
    gates = mmoe.gate_weights(h)
    assert gates.shape == (11, 3, 4) and (gates > 0).all()
    assert torch.allclose(gates.sum(dim=-1), torch.ones(11, 3), atol=1e-6)
    out = mmoe(h)
    experts = torch.stack([f(h) for f in mmoe.experts], dim=1)
    assert out.shape == (11, 3, 6)
    assert torch.allclose(out, torch.einsum("bte,bed->btd", gates, experts), atol=1e-6)
    # a convex combination stays between the smallest and the largest expert, coordinate by coordinate
    low, high = experts.min(dim=1).values[:, None], experts.max(dim=1).values[:, None]
    assert (out >= low - 1e-6).all() and (out <= high + 1e-6).all()
    # the tasks have their own gates: their mixtures differ, and every gate and expert gets a gradient
    assert not torch.allclose(gates[:, 0], gates[:, 1])
    out.pow(2).sum().backward()
    assert mmoe.gates.weight.grad.abs().sum() > 0
    assert all(f[0].weight.grad.abs().sum() > 0 for f in mmoe.experts)
    # one expert is a plain shared bottom: the gate has nothing to choose
    single = T.MMoE(9, 1, (6,), 3)
    assert torch.allclose(single.gate_weights(h), torch.ones(11, 3, 1))


def test_feature_input_embeds_each_field_in_its_own_rows_and_standardises():
    net_in = T.FeatureInput((3, 4), n_dense=2, emb_dim=2)
    assert net_in.offsets.tolist() == [0, 3] and net_in.emb.num_embeddings == 7 and net_in.out_dim == 6
    net_in.set_scaling(np.array([[1.0, 10.0], [3.0, 30.0]]))
    x = torch.tensor([[2.0, 0.0, 2.0, 20.0], [0.0, 3.0, 3.0, 1000.0]])
    out = net_in(x)
    assert torch.equal(out[0, :2], net_in.emb.weight[2]) and torch.equal(out[0, 2:4], net_in.emb.weight[3])
    assert torch.equal(out[1, 2:4], net_in.emb.weight[6])
    assert torch.allclose(out[0, 4:], torch.zeros(2), atol=1e-6)
    assert out[1, 4].item() == pytest.approx(1.0) and out[1, 5].item() == T.DENSE_CLIP  # clipped


def test_forward_returns_the_chain_products_then_the_towers():
    torch.manual_seed(0)
    spec = synthetic_funnel(n=50).spec
    net = T.build(spec, _small()).eval()
    x = torch.from_numpy(T.random_rows(spec, 64))
    with torch.no_grad():
        out, logits = net(x), net.logits(x)
    assert out.shape == (64, 6)
    chain, towers = out[:, :3], out[:, 3:]
    assert torch.allclose(towers, torch.sigmoid(logits), atol=1e-6)
    assert torch.allclose(chain, torch.cumprod(towers, dim=1), atol=1e-6)
    assert (chain[:, 1:] <= chain[:, :-1]).all()  # a later stage is never more likely than an earlier one
    assert torch.allclose(T.chain_log_probs(logits).exp(), chain, atol=1e-6)
    plain = T.build(spec, replace(_small(), chain=False)).eval()
    with torch.no_grad():
        out = plain(x)
    assert torch.equal(out[:, :3], out[:, 3:])


def test_esmm_loss_is_cross_entropy_on_the_products_over_every_row():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, (200, 3))
    y = np.zeros((200, 3))
    y[:, 0] = rng.random(200) < 0.5
    y[:, 1] = y[:, 0] * (rng.random(200) < 0.5)
    y[:, 2] = y[:, 1] * (rng.random(200) < 0.5)
    p = np.cumprod(1 / (1 + np.exp(-z)), axis=1)
    want = -(y * np.log(p) + (1 - y) * np.log(1 - p)).sum(axis=1).mean()
    got = T.esmm_loss(torch.tensor(z, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    assert got.item() == pytest.approx(want, rel=1e-5)
    # finite at the extremes, where the product is 0 or 1 in float32
    extreme = torch.tensor([[60.0, 60.0, 60.0], [-60.0, 5.0, 5.0], [60.0, -60.0, 0.0]])
    for labels in ([1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]):
        assert torch.isfinite(T.esmm_loss(extreme, torch.tensor([labels] * 3)))
    # the entire space: a row that was never clicked still sends a gradient to the cart tower (through
    # the product), which a model fitted on clicked rows alone would never see
    logits = torch.zeros(1, 3, requires_grad=True)
    T.esmm_loss(logits, torch.zeros(1, 3)).backward()
    assert (logits.grad[0] > 0).all()
    # two stages, written out: l(y, p1) + l(y & z, p1 * p2), ESMM Eq. (3)
    two = torch.tensor([[0.3, -0.7]])
    p1, p2 = torch.sigmoid(two[0, 0]), torch.sigmoid(two[0, 1])
    assert T.esmm_loss(two, torch.tensor([[1.0, 0.0]])).item() == pytest.approx(
        (-torch.log(p1) - torch.log(1 - p1 * p2)).item(), rel=1e-6
    )
    assert T.independent_loss(two, torch.tensor([[1.0, 0.0]])).item() == pytest.approx(
        (-torch.log(p1) - torch.log(1 - p2)).item(), rel=1e-6
    )


# --------------------------------------------------------------------------------------
# what the pieces buy, on data whose truth is known
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def planted() -> FunnelData:
    # purchase given cart depends only on two feature crosses; clicks and carts are frequent
    return synthetic_funnel(n=30_000, seed=0, rates=(0.0, 0.0, 0.0))


def _conditional_purchase_auc(data: FunnelData, out: np.ndarray) -> float:
    te = data.rows(TEST)
    carted = te[data.y[te, 1] > 0]
    return mm.auc(data.y[carted, 2], out[carted, 5])


def test_cross_layers_learn_a_planted_feature_cross_that_a_no_cross_model_cannot(planted):
    """With linear experts and towers the cross network is the only source of feature interactions,
    so the comparison isolates it: same inputs, same loss, same training, cross layers on or off."""
    linear = T.NetConfig(emb_dim=6, n_experts=1, expert_dims=(), tower_dims=())
    te = planted.rows(TEST)
    scores = {}
    for name, cfg in (
        ("cross", replace(linear, cross_layers=2)),
        ("no_cross", replace(linear, cross_layers=0)),
    ):
        _, out, _ = T.tune_then_refit(
            lambda c=cfg: T.build(planted.spec, c), planted, [0, 1, 2], _cpu(), name
        )
        scores[name] = {
            "conditional_auc": _conditional_purchase_auc(planted, out),
            "log_loss": mm.log_loss(planted.y[te, 2], out[te, 2]),
        }
    carted = te[planted.y[te, 1] > 0]
    ceiling = mm.auc(planted.y[carted, 2], planted.truth[carted, 5])
    assert ceiling > 0.85
    assert abs(scores["no_cross"]["conditional_auc"] - 0.5) < 0.06  # no main effects to find
    assert scores["cross"]["conditional_auc"] > 0.75
    assert scores["cross"]["log_loss"] < scores["no_cross"]["log_loss"] - 0.01


def test_full_model_recovers_the_planted_funnel(planted):
    te = planted.rows(TEST)
    _, out, rep = T.tune_then_refit(
        lambda: T.build(planted.spec, _small()), planted, [0, 1, 2], _cpu(), "multitask"
    )
    assert rep["refit"]["epochs_run"] == rep["tune"]["best_epoch"] <= rep["tune"]["epochs_run"]
    assert rep["refit"]["rows"] == len(planted.rows(TRAIN, VAL)) and rep["tune"]["rows"] == len(
        planted.rows(TRAIN)
    )
    for k in range(3):
        model = mm.log_loss(planted.y[te, k], out[te, k])
        oracle = mm.log_loss(planted.y[te, k], planted.truth[te, k])
        floor = mm.log_loss(planted.y[te, k], np.full(len(te), planted.y[:, k].mean()))
        # at least a third of the way from the base rate to the true probabilities, at every stage
        assert oracle <= model < oracle + 0.67 * (floor - oracle), (k, oracle, model, floor)


@pytest.fixture(scope="module")
def scarce() -> dict:
    """Few clicks, and the cart stage shares a per-shelf effect with the click stage."""
    data = synthetic_funnel(n=40_000, seed=1, shelves=60, shared=1.5, rates=(-3.2, -0.5, 0.0), cross=0.0)
    run = T.train_all(data, _small(), _cpu(), models=("multitask", "conditional_chain"))
    return {"data": data, **run}


def test_chain_is_calibrated_over_impressions_where_a_clicked_only_model_is_not(scarce):
    """The conversion model of the conventional pipeline is fitted on clicked rows. Its output is a
    probability among clicks; read as a probability per impression it is far off. The chain's product
    is fitted on every impression and is calibrated there."""
    data = scarce["data"]
    te = data.rows(TEST)
    cart = data.y[te, 1]
    chain = scarce["predictions"]["multitask"][te, 1]
    clicked_only = scarce["conditional"]["conditional_chain"][te, 1]
    rate = cart.mean()
    assert mm.ece(cart, chain) < 0.5 * rate
    assert mm.ece(cart, clicked_only) > 5 * mm.ece(cart, chain)
    assert abs(chain.mean() / rate - 1) < 0.4 and clicked_only.mean() / rate > 5


def test_conventional_chain_is_the_product_of_its_conditional_models(scarce):
    """The baseline ESMM argues against: p(click) from an all-rows model times p(cart | click) from a
    model fitted on clicked rows. No claim is made here about which of the two chains is closer to the
    truth: on this planted funnel, as on the real tables, neither is reliably ahead."""
    data = scarce["data"]
    te = data.rows(TEST)
    assert data.y[data.split == TRAIN, 0].sum() < 0.12 * (data.split == TRAIN).sum()
    assert np.allclose(
        scarce["predictions"]["conditional_chain"],
        np.cumprod(scarce["conditional"]["conditional_chain"], axis=1),
    )
    floor = mm.log_loss(data.y[te, 1], np.full(len(te), data.y[data.split == TRAIN, 1].mean()))
    for name in ("multitask", "conditional_chain"):
        assert mm.log_loss(data.y[te, 1], scarce["predictions"][name][te, 1]) < floor, name


# --------------------------------------------------------------------------------------
# export and serving
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def exported(tmp_path_factory) -> dict:
    """A store-shaped model (17 features, an item table) trained for a moment on simulated rows."""
    from reco.rank.multitask_sim import prepare_sim

    world = World.synthetic(seed=0)
    data, items = prepare_sim(world, n_requests=3000, slate=4, pool=12, batch=1000, seed=0, save=False)
    out = tmp_path_factory.mktemp("multitask")
    quick = replace(_cpu(), epochs=3, patience=2)
    run = T.train_all(data, _small(), quick, out_dir=out, items=items, models=("multitask", "single_task"))
    return {"dir": out, "data": data, "world": world, "run": run}


def test_onnx_graph_matches_pytorch_to_1e_5_on_random_rows(exported, tmp_path):
    assert exported["run"]["export"]["parity_max_abs_diff"] < 1e-5
    assert exported["run"]["export"]["parity_rows"] >= 2048
    # an independent check on a freshly built net, with rows it has never seen
    torch.manual_seed(1)
    spec = exported["data"].spec
    net = T.build(spec, T.NetConfig()).eval()
    net.input.set_scaling(exported["data"].x[:, spec.n_cat :])
    info = T.export(net, spec, tmp_path / "m", seed=5)
    rows = T.random_rows(spec, 3000, 99, net.input.mean.numpy(), net.input.std.numpy())
    with torch.no_grad():
        want = net(torch.from_numpy(rows)).numpy()
    scorer = M.MultiTaskScorer.load(tmp_path / "m")
    got = np.concatenate([scorer.predict(rows), scorer.predict_conditional(rows)], axis=1)
    assert got.shape == want.shape == (3000, 6)
    assert float(np.abs(got - want).max()) < 1e-5 and info["parity_max_abs_diff"] < 1e-5


def test_saved_model_serves_without_torch_and_is_labelled_simulated(exported):
    out = exported["dir"]
    assert {p.name for p in (out / "model").iterdir()} == {"model.onnx", "spec.json", "items.npz"}
    data = exported["data"]
    te = data.rows(TEST)[:50]
    np.save(out / "rows.npy", data.x[te])
    code = (
        "import sys, json, numpy as np\n"
        "from reco.rank.multitask import MultiTaskScorer\n"
        f"s = MultiTaskScorer.load(r'{out / 'model'}')\n"
        f"p = s.predict(np.load(r'{out / 'rows.npy'}'))\n"
        "h = np.array([-1, -1, 3, 11]); c = np.array([5, 6, 7, 8, 9])\n"
        "named = s.score_candidates(h, c, position=0)\n"
        "assert 'torch' not in sys.modules, 'the serving path imported torch'\n"
        "print(json.dumps({'p': p.tolist(), 'simulated': s.simulated, 'tasks': list(s.tasks),\n"
        "                  'named': {k: v.tolist() for k, v in named.items()}}))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    served = json.loads(done.stdout.strip().splitlines()[-1])
    assert served["simulated"] is True and served["tasks"] == ["click", "cart", "purchase"]
    assert np.allclose(served["p"], exported["run"]["predictions"]["multitask"][te], atol=1e-5)
    named = served["named"]
    assert set(named) == {"click", "cart", "purchase"} and len(named["click"]) == 5
    assert all(
        c >= k >= b >= 0 for c, k, b in zip(named["click"], named["cart"], named["purchase"], strict=True)
    )


def test_scorer_tolerates_bad_rows_and_refuses_wrong_shapes(exported):
    scorer = M.MultiTaskScorer.load(exported["dir"] / "model")
    data = exported["data"]
    rows = data.x[:6].copy()
    base = scorer.predict(rows)
    assert base.shape == (6, 3) and (base >= 0).all() and (base <= 1).all()
    assert scorer.predict(rows[:0]).shape == (0, 3)
    bad = rows.copy()
    bad[0, 0] = 10_000  # a category code outside the vocabulary is read as "unknown", not as a crash
    bad[1, 0] = -3
    bad[2, 8] = np.nan
    out = scorer.predict(bad)
    assert np.isfinite(out).all() and np.allclose(out[3:], base[3:], atol=1e-7)
    unknown = rows[:1].copy()
    unknown[0, 0] = 0
    assert np.allclose(out[0], scorer.predict(unknown)[0], atol=1e-7)
    with pytest.raises(ValueError, match="columns"):
        scorer.predict(rows[:, :5])
    # scoring a request equals scoring its feature rows; the slot moves the click probability only
    # through the position feature
    history, cand = np.array([-1, 4, 9, 2]), np.array([20, 21, 22])
    named = scorer.score_candidates(history, cand, position=1)
    direct = scorer.predict(M.store_features(scorer.items, history, cand, position=1))
    assert np.allclose(np.column_stack([named[t] for t in scorer.tasks]), direct, atol=1e-7)
    bare = M.MultiTaskScorer(scorer.spec, (exported["dir"] / "model" / "model.onnx").read_bytes())
    with pytest.raises(RuntimeError, match="item table"):
        bare.score_candidates(history, cand)


def test_train_all_writes_what_the_report_reads(exported):
    out, run, data = exported["dir"], exported["run"], exported["data"]
    summary = json.loads((out / "training.json").read_text(encoding="utf-8"))
    assert summary["simulated"] is True and summary["device"] == "cpu" and summary["source"] == "sim"
    assert set(summary["fits"]) == {"multitask", "single_task"}
    assert set(summary["fits"]["single_task"]) == {"click", "cart", "purchase"}
    with np.load(out / "predictions_torch.npz") as z:
        assert set(z.files) == {"p__multitask", "p__single_task", "c__multitask"}
        assert z["p__multitask"].shape == data.y.shape  # every row, so the report can pick the test rows
    assert np.allclose(
        run["predictions"]["multitask"], np.cumprod(run["conditional"]["multitask"], axis=1), atol=1e-6
    )
    from reco.rank.multitask_report import evaluate_source, lab_doc

    result = evaluate_source(data, run["predictions"], run["conditional"], summary, n_boot=20)
    assert result["epochs"]["multitask"] == summary["fits"]["multitask"]["refit"]["epochs_run"]
    doc = lab_doc([result])
    assert doc["data"]["badges"][0] == {"label": "Simulated data", "tone": "warning"}
    assert any("trained on cpu" in b["label"] for b in doc["data"]["badges"])
