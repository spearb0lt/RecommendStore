"""The PyTorch trainers: the properties that make their numbers trustworthy.

Everything runs on the CPU on the synthetic dataset, so the same tests run in CI.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.train

import polars as pl  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from reco.data.store import TRAIN, VAL  # noqa: E402
from reco.eval.evaluator import EvalConfig, evaluate  # noqa: E402
from reco.models import load_model  # noqa: E402
from reco.models.base import HistoryBatch  # noqa: E402
from reco.models.popularity import RandomRecommender  # noqa: E402
from reco.train import common, multvae, pooled, sequential, twotower  # noqa: E402

SMALL = {"d": 16, "epochs": 4, "batch_size": 128, "max_len": 12}


def _ndcg(model, ds) -> float:
    return evaluate(model, ds, EvalConfig(split=VAL, ks=(10,), n_boot=0)).metrics["ndcg@10"]["value"]


@pytest.fixture(scope="module")
def random_floor(tiny_ds) -> float:
    return _ndcg(RandomRecommender(seed=0).fit(tiny_ds, upto=TRAIN), tiny_ds)


@pytest.fixture(scope="module")
def ds_with_items(tiny_ds):
    """The synthetic dataset with an item table, which the two-tower's content features read."""
    n = tiny_ds.n_items
    frame = pl.DataFrame(
        {
            "item_idx": np.arange(n, dtype=np.int32),
            "brand": [None if i % 11 == 0 else f"brand{i % 9}" for i in range(n)],
        }
    )
    tiny_ds.__dict__["items_frame"] = frame
    return tiny_ds


# ---------------------------------------------------------------------------------- data views


def test_padded_sequences_equal_the_per_user_loop(tiny_ds):
    hist = tiny_ds.histories(TRAIN)
    seqs, users = common.padded_sequences(hist, max_len=7, min_len=2)
    assert (hist.lengths()[users] >= 2).all() and len(users) == int((hist.lengths() >= 2).sum())
    loop = HistoryBatch.from_histories(hist, users).padded(7)
    assert np.array_equal(seqs, loop)


def test_batches_respect_the_target_budget():
    rng = np.random.default_rng(0)
    lengths = rng.integers(2, 51, size=2000)
    chunks = sequential._length_bucketed_batches(lengths, batch_size=64, max_targets=500, rng=rng)
    assert sorted(np.concatenate(chunks).tolist()) == list(range(2000))  # every row exactly once
    for c in chunks:
        assert len(c) <= 64
        assert (lengths[c] - 1).sum() <= 500 or len(c) == 1


# ---------------------------------------------------------------------------------- losses


def test_gbce_beta_endpoints():
    k, n = 256, 48000
    alpha = k / (n - 1)
    assert sequential.gbce_beta(k, n, 0.0) == pytest.approx(1.0)  # plain BCE
    assert sequential.gbce_beta(k, n, 1.0) == pytest.approx(alpha)  # fully calibrated
    assert alpha < sequential.gbce_beta(k, n, 0.75) < 1.0


def test_losses_match_hand_computation():
    torch.manual_seed(0)
    table = torch.randn(6, 4)  # 5 items + padding row
    hid = torch.randn(3, 4)
    targets = torch.tensor([1, 3, 5])
    full = sequential.sequence_loss(hid, targets, table, "full_ce")
    logits = hid @ table[1:].T
    by_hand = -torch.log_softmax(logits, dim=1)[torch.arange(3), targets - 1].mean()
    assert full.item() == pytest.approx(by_hand.item(), rel=1e-6)

    gen = torch.Generator().manual_seed(1)
    bce = sequential.sequence_loss(hid, targets, table, "bce", generator=gen)
    gen = torch.Generator().manual_seed(1)
    neg = torch.randint(1, 6, (3, 1), generator=gen)
    pos_s = (hid * table[targets]).sum(-1)
    neg_s = (hid * table[neg[:, 0]]).sum(-1)
    keep = (neg[:, 0] != targets).float()
    expected = (-(F.logsigmoid(pos_s) + F.logsigmoid(-neg_s) * keep) / 2).mean()
    assert bce.item() == pytest.approx(expected.item(), rel=1e-6)


def test_sampled_softmax_ignores_a_negative_that_is_the_target():
    table = torch.randn(3, 4)  # two items: every draw of the other item's id is a real negative
    hid = torch.randn(5, 4)
    targets = torch.tensor([1, 1, 2, 2, 1])
    loss = sequential.sequence_loss(
        hid, targets, table, "sampled_softmax", n_neg=64, generator=torch.Generator()
    )
    # with both items among the negatives, the loss is exactly the two-way cross-entropy
    two_way = F.cross_entropy(hid @ table[1:].T, targets - 1)
    pos = (hid * table[targets]).sum(-1)
    other = (hid * table[3 - targets]).sum(-1)
    counts_free = -(pos - torch.logsumexp(torch.stack([pos, other]), dim=0)).mean()
    assert two_way.item() == pytest.approx(counts_free.item(), rel=1e-6)
    assert loss.item() >= two_way.item() - 1e-6  # repeated negatives only add mass to the denominator
    assert math.isfinite(loss.item())


def test_vae_loss_terms():
    x = torch.tensor([[1.0, 0.0, 1.0]])
    logits = torch.tensor([[0.2, -0.1, 0.4]])
    mu, logvar = torch.zeros(1, 2), torch.zeros(1, 2)
    _, nll, kl = multvae.vae_loss(logits, x, mu, logvar, beta=0.3)
    assert kl.item() == pytest.approx(0.0, abs=1e-7)  # the posterior equals the prior
    ls = torch.log_softmax(logits, dim=1)
    assert nll.item() == pytest.approx(-(ls[0, 0] + ls[0, 2]).item(), rel=1e-6)
    _, _, kl2 = multvae.vae_loss(logits, x, torch.ones(1, 2), logvar, beta=0.3)
    assert kl2.item() == pytest.approx(1.0, rel=1e-6)  # 0.5 * sum(mu^2) with unit variance


def test_logq_correction_and_duplicate_masking():
    user = F.normalize(torch.randn(4, 8), dim=-1)
    item = F.normalize(torch.randn(4, 8), dim=-1)
    targets = torch.tensor([0, 1, 0, 2])  # rows 0 and 2 share a target
    plain = twotower.corrected_logits(user, item, targets, None, temperature=0.5)
    raw = user @ item.T / 0.5
    assert plain[0, 2].item() < -1e8 and plain[2, 0].item() < -1e8  # the duplicate is not a negative
    assert torch.allclose(plain[1], raw[1]) and plain[0, 0].item() == pytest.approx(raw[0, 0].item())
    log_p = torch.log(torch.tensor([0.5, 0.3, 0.2]))
    corrected = twotower.corrected_logits(user, item, targets, log_p, temperature=0.5)
    assert torch.allclose(corrected[1], raw[1] - log_p[targets])  # every column, the positive included


# ---------------------------------------------------------------------------------- architecture


def test_sasrec_is_causal_and_ignores_padding():
    torch.manual_seed(0)
    enc = sequential.SASRecEncoder(n_items=30, d=16, n_layers=2, n_heads=2, max_len=8, dropout=0.0).eval()
    seq = torch.tensor([[0, 0, 3, 7, 9, 2, 5, 4]])
    with torch.no_grad():
        base = enc.hidden(seq)
        later = seq.clone()
        later[0, -1] = 11  # change the last item only
        changed = enc.hidden(later)
        trimmed = enc.hidden(seq[:, 2:])  # the same sequence without its padding columns
    assert torch.allclose(base[0, :-1], changed[0, :-1], atol=1e-6)  # earlier positions cannot see it
    assert not torch.allclose(base[0, -1], changed[0, -1])
    assert torch.allclose(base[0, 2:], trimmed[0], atol=1e-5)
    assert torch.isfinite(base).all()  # padded rows do not produce NaN


def test_hstu_is_causal_and_ignores_padding():
    torch.manual_seed(0)
    enc = sequential.HSTUEncoder(n_items=30, d=16, n_layers=2, n_heads=2, max_len=8, dropout=0.0).eval()
    with torch.no_grad():
        for block in enc.blocks:  # zero at the start; the test must see the bias at work
            block.rab.copy_(torch.randn(8))
    seq = torch.tensor([[0, 0, 3, 7, 9, 2, 5, 4]])
    with torch.no_grad():
        base = enc.hidden(seq)
        later = seq.clone()
        later[0, -1] = 11  # change the last item only
        changed = enc.hidden(later)
        trimmed = enc.hidden(seq[:, 2:])  # the same sequence without its padding columns
    assert torch.allclose(base[0, :-1], changed[0, :-1], atol=1e-6)  # earlier positions cannot see it
    assert not torch.allclose(base[0, -1], changed[0, -1])
    assert torch.allclose(base[0, 2:], trimmed[0], atol=1e-5)
    assert torch.isfinite(base).all()  # a padded row reads nothing and still produces no NaN


def test_hstu_layer_is_the_three_equations_of_the_paper():
    """Zhai et al. (ICML 2024), equations 1 to 3, written out with loops: silu weights that are
    not normalised over the sequence, a bias per distance, and the gate U in place of a
    feed-forward layer. Scaling and the input norm follow the authors' code (see `_HSTUBlock`)."""
    torch.manual_seed(0)
    d, heads, max_len, t = 8, 2, 6, 4
    dh = d // heads
    block = sequential._HSTUBlock(d, heads, dropout=0.0, max_len=max_len).eval()
    with torch.no_grad():
        block.rab.copy_(torch.randn(max_len))
    x = torch.randn(1, t, d)
    steps = torch.arange(t)
    allow = torch.ones(t, t, dtype=torch.bool).tril().unsqueeze(0)
    distance = (steps.unsqueeze(1) - steps.unsqueeze(0)).clamp(min=0)

    def silu(z):
        return z * torch.sigmoid(z)

    with torch.no_grad():
        got = block(x, allow, distance)[0]
        u, v, q, k = silu(block.uvqk(block.ln_in(x[0]))).split(d, dim=-1)  # (1)
        av = torch.zeros(t, d)
        weights = torch.zeros(heads, t, t)
        for h in range(heads):
            cols = slice(h * dh, (h + 1) * dh)
            for i in range(t):
                for j in range(i + 1):  # (2): position i reads positions up to i
                    w = silu(q[i, cols] @ k[j, cols] / dh**0.5 + block.rab[i - j]) / max_len
                    weights[h, i, j] = w
                    av[i, cols] += w * v[j, cols]
        want = x[0] + block.out(block.ln_av(av) * u)  # (3) and the residual
    assert torch.allclose(got, want, atol=1e-5)
    # no softmax: the weights of a row do not sum to one, and some are negative (silu dips below zero)
    assert not torch.allclose(weights.sum(-1), torch.ones(heads, t), atol=0.1)
    assert (weights < 0).any()


def test_gru_does_not_run_over_padding():
    torch.manual_seed(0)
    enc = sequential.GRUEncoder(n_items=30, d=16, hidden=24, max_len=8, dropout=0.0).eval()
    items = torch.tensor([[3, 7, 9, 2]])
    padded = torch.tensor([[0, 0, 0, 0, 3, 7, 9, 2]])
    with torch.no_grad():
        direct = enc.proj(enc.gru(enc.item_emb(items))[0])  # the GRU on the bare sequence
        got = enc.hidden(padded)
    assert torch.allclose(got[0, 4:], direct[0], atol=1e-6)


def test_prefix_and_target_never_leak_the_target():
    gen = torch.Generator().manual_seed(0)
    max_len = 6
    rows, lens = [], []
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(2, max_len + 2))
        events = rng.permutation(np.arange(1, 40))[:n]
        rows.append(np.concatenate([np.zeros(max_len + 1 - n, dtype=np.int64), events]))
        lens.append(n)
    batch = torch.from_numpy(np.stack(rows))
    lengths = torch.tensor(lens)
    seen_positions = set()
    for _ in range(20):
        prefix, target = twotower._prefix_and_target(batch, lengths, gen)
        for r in range(len(batch)):
            events = batch[r][batch[r] != 0].tolist()
            t = events.index(int(target[r]))
            assert t >= 1  # the first event has no history to predict it from
            assert prefix[r][prefix[r] != 0].tolist() == events[:t][-max_len:]
            assert int(prefix[r, -1]) == events[t - 1]  # right-aligned
            seen_positions.add((len(events), t))
    assert {(5, t) for t in range(1, 5)} <= seen_positions  # every later position can be the target


def test_lightgcn_serving_equals_full_propagation(tiny_ds):
    """With no user-id embeddings, three-layer LightGCN reduces to what GraphPooled serves."""
    from reco.models.latent import GraphPooled

    mat = tiny_ds.matrix(TRAIN).toarray().astype(np.float64)
    du, di = mat.sum(1, keepdims=True), mat.sum(0, keepdims=True)
    a_hat = mat / np.sqrt(np.maximum(du, 1) * np.maximum(di, 1))
    e0 = np.random.default_rng(0).normal(size=(tiny_ds.n_items, 8))
    u1 = a_hat @ e0
    i2 = a_hat.T @ u1
    u3 = a_hat @ i2
    final_user = (u1 + u3) / 2  # layers 0 and 2 of the users are zero
    final_item = (e0 + i2) / 2  # layers 1 and 3 of the items are zero
    reference = final_user @ final_item.T

    model = GraphPooled(label="lightgcn").set_embeddings(final_item, 1.0 / np.sqrt(np.maximum(di.ravel(), 1)))
    hist = tiny_ds.histories(TRAIN)
    users = np.flatnonzero(hist.lengths() > 0)[:50]
    scores = model.score(HistoryBatch.from_histories(hist, users))
    assert np.allclose(scores, reference[users], atol=1e-4)


# ---------------------------------------------------------------------------------- end to end


def _roundtrip(model, ds, tmp_path):
    hist = ds.histories(TRAIN)
    users = np.flatnonzero(hist.lengths() > 0)[:20]
    batch = HistoryBatch.from_histories(hist, users)
    before = model.score(batch)
    model.save(tmp_path / model.name)
    again = load_model(tmp_path / model.name)
    assert type(again) is type(model) and again.name == model.name
    assert np.allclose(again.score(batch), before, atol=1e-5)
    return before


@pytest.mark.parametrize(
    ("arch", "loss", "learns_fast"),
    [
        ("sasrec", "full_ce", True),
        ("sasrec", "sampled_softmax", True),
        ("sasrec", "bce", True),
        # gBCE with many negatives first pushes every score down and only then separates the
        # items (the paper trains it for a long time); six epochs on 530 sequences are inside that
        # plateau, so here it is checked for correctness, not for accuracy
        ("sasrec", "gbce", False),
        ("gru4rec", "full_ce", True),
        ("hstu", "full_ce", True),
        ("hstu", "sampled_softmax", True),
    ],
)
def test_sequence_models_train_export_and_reload(tiny_ds, tmp_path, random_floor, arch, loss, learns_fast):
    # small batches: the synthetic set has 530 sequences, and the models need a few hundred steps
    params = {**SMALL, "loss": loss, "n_neg": 32, "lr": 5e-3, "epochs": 6, "batch_size": 16}
    model, report = sequential.fit_sequential(
        arch, tiny_ds, TRAIN, params, label=f"{arch}_{loss}", device="cpu"
    )
    assert report.parity_max_abs_diff is not None and report.parity_max_abs_diff < 1e-3
    assert 1 <= report.best_epoch <= report.epochs_run <= 6
    assert all(np.isfinite(h["loss"]) for h in report.history)
    if learns_fast:
        assert report.best_metric > 2 * random_floor
    scores = _roundtrip(model, tiny_ds, tmp_path)
    assert scores.shape[1] == tiny_ds.n_items and np.isfinite(scores).all()
    empty = model.score(HistoryBatch(items=[np.array([], dtype=np.int32)]))
    assert not empty.any()  # no history, no signal


def test_refit_without_validation_runs_the_given_epochs(tiny_ds):
    params = {**SMALL, "epochs": 3}
    _, report = sequential.fit_sequential("sasrec", tiny_ds, VAL, params, validate=False, device="cpu")
    assert report.epochs_run == 3 and report.best_epoch == 3 and report.best_metric is None
    assert all("val" not in h for h in report.history)
    with pytest.raises(AssertionError):  # stopping on the test period is refused
        sequential.fit_sequential("sasrec", tiny_ds, VAL, params, validate=True, device="cpu")


def test_training_period_refit_uses_the_saved_settings_and_never_the_test_period(
    tiny_ds, tmp_path, monkeypatch
):
    import yaml

    from reco import config
    from reco.train import runner

    cfg_dir = tmp_path / "configs" / "models"
    cfg_dir.mkdir(parents=True)
    saved = {
        "model": "bpr",
        "params": {**SMALL, "lr": 2e-2, "epochs": 3},
        "trials": 10,
        "validation_score": 0.5,
    }
    (cfg_dir / "bpr.yaml").write_text(yaml.safe_dump({**saved, "dataset_version": tiny_ds.version}))
    monkeypatch.setattr(config, "CONFIGS", tmp_path / "configs")
    monkeypatch.setattr(runner, "MODEL_TRAIN_DIR", tmp_path / "models_train")
    seen: dict = {}

    def scored(model, ds, split, fit_seconds=None, notes=None, max_users=None, **_):
        seen.update(split=split, notes=notes)
        return evaluate(model, ds, EvalConfig(split=split, ks=(10,), n_boot=0))

    monkeypatch.setattr(runner, "evaluate_and_save", scored)
    out = runner.refit_training_period("bpr", tiny_ds, device="cpu")
    assert seen["split"] == VAL and "fitted again" in seen["notes"] and "10 tuning trial(s)" in seen["notes"]
    assert out["epochs"] == 3 and out["tuning_validation_score"] == 0.5 and out["val"]["ndcg@10"] > 0
    model = load_model(tmp_path / "models_train" / "bpr")
    assert model.meta["trained_upto"] == "train" and model.params["epochs"] == 3
    assert not (tmp_path / "models").exists()  # the served model is not touched

    (cfg_dir / "bpr.yaml").write_text(yaml.safe_dump({**saved, "dataset_version": "another"}))
    with pytest.raises(ValueError, match="chosen on dataset another"):
        runner.refit_training_period("bpr", tiny_ds, device="cpu")


def test_refit_from_settings_fits_both_copies_without_a_search_and_refuses_a_second_test_read(
    tiny_ds, tmp_path, monkeypatch
):
    import yaml

    from reco import config
    from reco.data.store import TEST
    from reco.train import runner

    cfg_dir = tmp_path / "configs" / "models"
    cfg_dir.mkdir(parents=True)
    saved = {
        "model": "bpr",
        "params": {**SMALL, "lr": 2e-2, "epochs": 3},
        "trials": 10,
        "validation_score": 0.5,
        "dataset_version": tiny_ds.version,
    }
    (cfg_dir / "bpr.yaml").write_text(yaml.safe_dump(saved))
    monkeypatch.setattr(config, "CONFIGS", tmp_path / "configs")
    monkeypatch.setattr(runner, "MODEL_TRAIN_DIR", tmp_path / "models_train")
    monkeypatch.setattr(runner, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(runner, "EVAL_DIR", tmp_path / "eval")
    seen: list = []

    def scored(model, ds, split, fit_seconds=None, notes=None, max_users=None, **_):
        seen.append((split, notes))
        return evaluate(model, ds, EvalConfig(split=split, ks=(10,), n_boot=0))

    monkeypatch.setattr(runner, "evaluate_and_save", scored)
    out = runner.refit_from_settings("bpr", tiny_ds, device="cpu")
    assert [split for split, _ in seen] == [VAL, TEST]  # one read of each period, validation first
    assert "no search" in seen[1][1] and "10 tuning trial(s)" in seen[1][1]
    assert out["trials"] == [] and out["params"]["epochs"] == 3 and out["test"]["ndcg@10"] > 0
    assert out["refit_from_settings"] == {"trials_of_the_search": 10, "tuning_validation_score": 0.5}
    train_copy, served = (
        load_model(tmp_path / "models_train" / "bpr"),
        load_model(tmp_path / "models" / "bpr"),
    )
    assert train_copy.meta["trained_upto"] == "train" and served.meta["trained_upto"] == "val"
    assert served.params["epochs"] == 3 and not (tmp_path / "eval" / "tuning").exists()

    row = tmp_path / "eval" / "test" / "bpr.json"
    row.parent.mkdir(parents=True)
    row.write_text("{}")
    with pytest.raises(FileExistsError, match="read the test period for bpr already"):
        runner.refit_from_settings("bpr", tiny_ds, device="cpu")
    assert len(seen) == 2  # refused before any fit
    runner.refit_from_settings("bpr", tiny_ds, device="cpu", replace=True)
    assert len(seen) == 4


def test_bpr_trains_and_reloads(tiny_ds, tmp_path, random_floor):
    model, report = pooled.fit_bpr(tiny_ds, TRAIN, {**SMALL, "lr": 2e-2, "epochs": 8}, device="cpu")
    assert report.best_metric > 2 * random_floor
    _roundtrip(model, tiny_ds, tmp_path)


def test_lightgcn_trains_exports_and_reloads(tiny_ds, tmp_path, random_floor):
    model, report = pooled.fit_lightgcn(tiny_ds, TRAIN, {**SMALL, "lr": 2e-2, "epochs": 8}, device="cpu")
    assert report.parity_max_abs_diff < 1e-3
    assert report.best_metric > 2 * random_floor
    _roundtrip(model, tiny_ds, tmp_path)


def test_multvae_trains_exports_and_reloads(tiny_ds, tmp_path, random_floor):
    params = {"hidden": 32, "latent": 8, "epochs": 6, "batch_size": 64, "anneal_steps": 20, "lr": 5e-3}
    model, report = multvae.fit_multvae(tiny_ds, TRAIN, params, device="cpu")
    assert report.parity_max_abs_diff < 1e-3
    assert report.best_metric > 2 * random_floor
    _roundtrip(model, tiny_ds, tmp_path)


def test_twotower_trains_exports_and_places_cold_items(ds_with_items, tmp_path, random_floor):
    params = {
        **SMALL,
        "id_dim": 16,
        "hidden": 32,
        "epochs": 8,
        "batch_size": 128,
        "use_text": False,
        "lr": 5e-3,
    }
    model, report = twotower.fit_twotower(ds_with_items, TRAIN, params, device="cpu", eval_every=1)
    assert report.parity_max_abs_diff < 1e-3
    assert report.best_metric > 2 * random_floor
    _roundtrip(model, ds_with_items, tmp_path)
    norms = np.linalg.norm(model.item_emb, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)  # every item, cold ones included, has a unit vector


def test_item_features_use_no_interaction_data(ds_with_items):
    feats = twotower.item_features(ds_with_items, use_text=False)
    assert feats["brand"].min() == 0 and feats["brand"].max() < feats["sizes"]["brand"]
    assert feats["band"].min() >= 1 and feats["band"].max() < feats["sizes"]["band"]  # every price is known
    assert feats["cat"].max() + 1 == feats["sizes"]["cat"]
    assert feats["text"] is None


def test_epoch_loop_restores_the_best_weights():
    layer = torch.nn.Linear(1, 1)
    values = iter([0.1, 0.5, 0.3, 0.2, 0.1])
    seen = []

    def one_epoch(epoch: int) -> float:
        with torch.no_grad():
            layer.weight.fill_(float(epoch))
        return 1.0

    def validate() -> float:
        seen.append(float(layer.weight))
        return next(values)

    report = common.EpochLoop(layer, epochs=10, validate=validate, patience=2).run(one_epoch)
    assert report.best_epoch == 2 and report.best_metric == 0.5
    assert report.epochs_run == 4  # two evaluations without improvement after epoch 2
    assert float(layer.weight) == 2.0  # the weights of the best epoch, not the last


def _semantic_net(seed: int = 0):
    """An untrained encoder-decoder over a small code table: enough to compare two ways of running it."""
    from reco.models import semantic as S
    from reco.train import semantic

    rng = np.random.default_rng(seed)
    index = S.CodeIndex.build(S.with_collision_code(rng.integers(0, 6, size=(90, 2))))
    params = {**semantic.SEMANTIC_DEFAULTS, "d": 32, "n_heads": 2, "enc_layers": 1, "dec_layers": 2}
    params |= {"ff_mult": 2, "max_len": 5, "beam": 12, "levels": 2, "codebook": 6}
    torch.manual_seed(seed)
    net = semantic.SemanticSeq2Seq(index.vocab, index.length, params).eval()
    with torch.no_grad():
        for prm in net.parameters():  # biases and norms away from their initial 0 and 1
            prm.add_(0.05 * torch.randn_like(prm))
        net.tok.weight[0].zero_()
    hist = [rng.integers(0, 90, size=n) for n in (1, 3, 5, 2, 5, 4)]
    src = index.history_tokens(HistoryBatch(items=hist), max_len=5)
    return net, index, params, src


def _one_prefix_per_row(net, memory, src, prefix):
    """The decoder as it was exported at first: every prefix is a row with its own copy of the memory."""
    x = net.tok(prefix) * net.scale + net.out_pos.weight
    for block in net.dec:
        x = block(x, memory, net.causal.unsqueeze(0), src.ne(0).unsqueeze(1))
    return net.head(net.dec_ln(x))


def test_semantic_decoder_gives_every_beam_what_a_row_of_its_own_would_get():
    from reco.models import semantic as S
    from reco.train import semantic

    net, index, _, src_np = _semantic_net()
    src = torch.from_numpy(src_np)
    rng = np.random.default_rng(1)
    targets = rng.integers(0, 90, size=(len(src), 7))
    prefix = torch.from_numpy(
        np.concatenate([np.full((len(src), 7, 1), S.BOS), index.tokens[targets][:, :, :-1]], axis=2)
    )
    with torch.no_grad():
        memory = net.encode(src)
        together = net.decode_beams(memory, src, prefix)
        rows = _one_prefix_per_row(
            net,
            memory.repeat_interleave(7, dim=0),
            src.repeat_interleave(7, dim=0),
            prefix.reshape(-1, index.length),
        ).reshape(together.shape)
        assert together.shape == (len(src), 7, index.length, index.vocab)
        assert torch.allclose(together, rows, atol=1e-5)
        # the first positions alone give the same logits: a position reads nothing after it
        assert torch.allclose(net.decode_beams(memory, src, prefix[:, :, :2]), rows[:, :, :2], atol=1e-5)
        assert torch.allclose(net.decode(memory, src, prefix[:, 0]), rows[:, 0], atol=1e-5)
        # and a history's logits do not depend on which other histories are in the batch
        alone = net.decode_beams(memory[2:3], src[2:3], prefix[2:3])
        assert torch.allclose(alone, together[2:3], atol=1e-5)

    # the search over the shared-memory decoder returns what the search over rows returns
    encode, decode = semantic.torch_callables(net, torch.device("cpu"))

    def decode_rows(memory, src, prefix):
        b, a, p = prefix.shape
        full = np.zeros((b * a, index.length), dtype=np.int64)
        full[:, :p] = prefix.reshape(b * a, p)
        with torch.no_grad():
            out = _one_prefix_per_row(
                net,
                torch.from_numpy(np.repeat(memory, a, axis=0)),
                torch.from_numpy(np.repeat(src, a, axis=0)),
                torch.from_numpy(full),
            )
        return out.numpy().reshape(b, a, index.length, -1)[:, :, :p]

    items, scores = S.beam_search(encode, decode, index, src_np, beam=12)
    ref_items, ref_scores = S.beam_search(encode, decode_rows, index, src_np, beam=12)
    assert (items == ref_items).all() and np.allclose(scores, ref_scores, atol=1e-4)


def test_a_semantic_model_exported_with_one_row_per_beam_is_refused_and_converted(tmp_path):
    from torch import nn

    from reco.models import semantic as S
    from reco.train import semantic

    net, index, params, src_np = _semantic_net(seed=3)

    class Rows(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, memory, src, prefix):
            return _one_prefix_per_row(self.net, memory, src, prefix)

    src_len, d = src_np.shape[1], 32
    enc = semantic._export(
        semantic._Encode(net),
        (torch.zeros(2, src_len, dtype=torch.long),),
        tmp_path / "e.onnx",
        ["src"],
        "memory",
    )
    example = (
        torch.zeros(2, src_len, d),
        torch.zeros(2, src_len, dtype=torch.long),
        torch.zeros(2, index.length, dtype=torch.long),
    )
    old = semantic._export(Rows(net), example, tmp_path / "d.onnx", ["memory", "src", "prefix"], "logits")
    old_bytes = old.read_bytes()

    # every decoder weight comes back from the old graph under its PyTorch name
    state = semantic.decoder_state_from_onnx(old_bytes)
    own = {k: v.numpy() for k, v in net.state_dict().items() if k.startswith(semantic._DECODER_PARTS)}
    assert own and set(own) <= set(state)
    assert all(np.allclose(state[k], v, atol=1e-7) for k, v in own.items())

    model = S.SemanticIDModel(label="semantic_ids", **params).attach(enc, old, index.codes, index.sizes)
    model.save(tmp_path / "semantic_ids")
    batch = HistoryBatch(items=[np.array([4, 9, 30]), np.array([71])])
    with pytest.raises(RuntimeError, match="upgrade-semantic"):
        load_model(tmp_path / "semantic_ids").score(batch)

    backup = tmp_path / "_replaced" / "semantic_ids.decoder.onnx"
    diff = semantic.upgrade_decoder(tmp_path / "semantic_ids", backup=backup)
    assert diff < 1e-4 and backup.read_bytes() == old_bytes
    assert (tmp_path / "semantic_ids" / "encoder.onnx").read_bytes() == enc.read_bytes()
    served = load_model(tmp_path / "semantic_ids")
    items, scores = served.generate(batch)
    encode, decode = semantic.torch_callables(net, torch.device("cpu"))
    ref_items, ref_scores = S.generate(encode, decode, index, batch, params)
    assert (items == ref_items).all() and np.allclose(scores, ref_scores, atol=1e-4)
    assert items.shape == (2, 12) and items.min() >= 0
    with pytest.raises(ValueError, match="already"):
        semantic.upgrade_decoder(tmp_path / "semantic_ids")


def test_semantic_ids_train_export_and_reload(tiny_ds, tmp_path, random_floor):
    """Generative retrieval end to end on the CPU: IDs from content vectors, the encoder-decoder,
    validation through the served beam search, two ONNX graphs, and the round trip."""
    from reco.models.semantic import SemanticIDModel
    from reco.train import semantic

    content = np.random.default_rng(0).normal(size=(tiny_ds.n_items, 12)).astype(np.float32)
    params = {
        "levels": 2,
        "codebook": 8,
        "d": 32,
        "n_heads": 2,
        "enc_layers": 1,
        "dec_layers": 1,
        "ff_mult": 2,
        "max_len": 8,
        "beam": 40,
        "val_beam": 40,
        "lr": 3e-3,
        "batch_size": 64,
        "epochs": 8,
    }
    model, report = semantic.fit_semantic(tiny_ds, TRAIN, params, device="cpu", embeddings=content)
    assert isinstance(model, SemanticIDModel) and model.family == "generative"
    assert report.parity_max_abs_diff is not None and report.parity_max_abs_diff < 1e-3
    assert report.best_metric > 2 * random_floor
    ids = model.meta["semantic_ids"]
    assert (
        ids["levels"] == 2 and ids["distinct_tuples"] <= 64 < tiny_ds.n_items
    )  # so the collision code is used
    assert model.index.length == 3 and len(np.unique(model.index.codes, axis=0)) == tiny_ds.n_items

    scores = _roundtrip(model, tiny_ds, tmp_path)
    reached = np.isfinite(scores).sum(axis=1)
    assert scores.shape[1] == tiny_ds.n_items and (reached == 40).all()
    empty = model.score(HistoryBatch(items=[np.array([], dtype=np.int32)]))
    assert not empty.any()  # no history, no signal
    # the PyTorch search and the exported one agree on what they recommend
    hist = tiny_ds.histories(TRAIN)
    batch = HistoryBatch.from_histories(hist, np.flatnonzero(hist.lengths() > 0)[:20])
    top, _ = model.generate(batch, beam=10)
    assert top.shape == (20, 10) and top.min() >= 0 and all(len(set(r.tolist())) == 10 for r in top)
