"""R2: the SQN and SAC losses against hand computation, and training on planted patterns. Needs torch."""

from __future__ import annotations

import numpy as np
import pytest

from reco.models import load_model
from reco.rl import jobs
from reco.rl import preset_eval as pe

pytestmark = pytest.mark.train


@pytest.fixture(scope="module", autouse=True)
def _trainer():
    """Import torch and the trainer when a test of this module runs, never when it is collected: a
    run with `-m "not train"` must not load torch."""
    global torch, F, SQN_DEFAULTS, Dual, SQNNet, fit_sqn, sqn_losses, to_sequences
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from reco.rl.sqn import SQN_DEFAULTS, Dual, SQNNet, fit_sqn, sqn_losses, to_sequences


N_ITEMS = 12
SMALL = {"d": 16, "hidden": 16, "dropout": 0.0, "max_len": 4, "lr": 1e-2, "batch_size": 64}


def _batch(seed: int = 0, n: int = 6):
    g = torch.Generator().manual_seed(seed)
    seq = torch.randint(1, N_ITEMS + 1, (n, 4), generator=g)
    item = torch.randint(0, N_ITEMS, (n,), generator=g)
    next_seq = torch.cat([seq[:, 1:], (item + 1).unsqueeze(1)], dim=1)
    reward = torch.rand(n, generator=g)
    done = torch.tensor([0.0, 1.0, 0.0, 0.0, 1.0, 0.0])[:n]
    return seq, item, reward, next_seq, done


def _nets(mode: str = "sqn"):
    p = {**SQN_DEFAULTS, **SMALL, "mode": mode}
    torch.manual_seed(0)
    return SQNNet(N_ITEMS, p).eval(), SQNNet(N_ITEMS, p).eval()


def test_to_sequences_right_aligns_and_shifts_ids():
    states = np.array([[-1, -1, 3, 0], [5, 6, 7, 8]])
    assert to_sequences(states, 3).tolist() == [[0, 4, 1], [7, 8, 9]]
    assert to_sequences(states, 6).tolist() == [[0, 0, 0, 0, 4, 1], [0, 0, 6, 7, 8, 9]]


def test_sqn_loss_matches_the_paper_by_hand():
    """L = L_s + 1/2 (r + gamma * Q'(s', argmax_a Q(s', a)) - Q(s, a))^2, target r alone when done:
    the updated copy selects the next action, the other copy evaluates it (double Q-learning)."""
    main, other = _nets()
    seq, item, reward, next_seq, done = _batch()
    gamma = 0.5
    loss, parts = sqn_losses(main, other, seq, item, reward, next_seq, done, gamma, weight_actor=False)
    with torch.no_grad():
        q_main_next = main.qvalues(main.state(next_seq))
        q_other_next = other.qvalues(other.state(next_seq))
        a_star = q_main_next.argmax(dim=1)
        target = reward + gamma * (1 - done) * q_other_next[torch.arange(len(item)), a_star]
        s = main.state(seq)
        q_sa = main.qvalues(s)[torch.arange(len(item)), item]
        ce = F.cross_entropy(main.logits(s), item)
        expected = ce + 0.5 * ((target - q_sa) ** 2).mean()
        # the two copies disagree about the best next action somewhere, so the test tells selection from evaluation
        assert (a_star != q_other_next.argmax(dim=1)).any()
        assert torch.allclose(target[done.bool()], reward[done.bool()])
    assert float(loss.detach()) == pytest.approx(float(expected.detach()), rel=1e-5)
    assert float(parts["q_loss"]) == pytest.approx(float(0.5 * ((target - q_sa) ** 2).mean()), rel=1e-5)


def test_sac_weights_the_supervised_loss_by_a_detached_q_value():
    """L = mean(stop_gradient(Q(s, a)) * L_s) + L_q. The Q-head must receive no gradient from the
    actor term: its gradient under the SAC loss equals its gradient under L_q alone."""
    main, other = _nets("sac")
    seq, item, reward, next_seq, done = _batch()
    args = (main, other, seq, item, reward, next_seq, done, 0.5)
    loss, parts = sqn_losses(*args, weight_actor=True, normalize_weights=False)
    with torch.no_grad():
        s = main.state(seq)
        q_sa = main.qvalues(s)[torch.arange(len(item)), item]
        ce = F.cross_entropy(main.logits(s), item, reduction="none")
        expected = (q_sa * ce).mean() + parts["q_loss"]
    assert float(loss.detach()) == pytest.approx(float(expected.detach()), rel=1e-5)

    main.zero_grad()
    loss.backward()
    sac_grad = main.q.weight.grad.clone()
    main.zero_grad()
    s = main.state(seq)
    q_only = main.qvalues(s)[torch.arange(len(item)), item]
    with torch.no_grad():
        a_star = main.qvalues(main.state(next_seq)).argmax(dim=1, keepdim=True)
        target = reward + 0.5 * (1 - done) * other.qvalues(other.state(next_seq)).gather(1, a_star).squeeze(1)
    (0.5 * ((target - q_only) ** 2).mean()).backward()
    assert torch.allclose(sac_grad, main.q.weight.grad, atol=1e-6)

    # the normalised form used for the presets: weights are non-negative with batch mean one
    norm_loss, _ = sqn_losses(*args, weight_actor=True, normalize_weights=True)
    with torch.no_grad():
        w = q_sa.clamp(min=0)
        w = w / w.mean().clamp(min=1e-8)
        assert float(norm_loss) == pytest.approx(float((w * ce).mean() + parts["q_loss"]), rel=1e-5)


def test_the_target_leaves_both_copies_in_the_mode_they_came_in():
    """Dropout is off for the target only. The copy that evaluates a batch is updated in another one:
    left in evaluation mode it would train without dropout from then on (found 2027-01-01, when a
    cuDNN GRU refused the backward pass)."""
    p = {**SQN_DEFAULTS, **SMALL, "mode": "sqn", "dropout": 0.5}
    torch.manual_seed(0)
    main, other = SQNNet(N_ITEMS, p).train(), SQNNet(N_ITEMS, p).train()
    batch = _batch()
    for first, second in ((main, other), (other, main), (main, other)):
        loss, _ = sqn_losses(first, second, *batch, 0.5, weight_actor=False)
        assert first.training and second.training
        loss.backward()
    # with dropout on, two passes over the same batch differ; the target itself does not
    a, _ = sqn_losses(main, other, *batch, 0.5, weight_actor=False)
    b, _ = sqn_losses(main, other, *batch, 0.5, weight_actor=False)
    assert float(a.detach()) != float(b.detach())
    main.eval(), other.eval()
    sqn_losses(main, other, *batch, 0.5, weight_actor=False)
    assert not main.training and not other.training


def _planted(n: int = 3000, seed: int = 0):
    """Next item = last item + 1 (mod N): a pattern any sequence model must learn."""
    rng = np.random.default_rng(seed)
    start = rng.integers(0, N_ITEMS, n)
    states = np.stack([(start + j) % N_ITEMS for j in range(4)], axis=1).astype(np.int32)
    states[rng.random(n) < 0.3, 0] = -1  # some shorter histories
    items = ((states[:, -1] + 1) % N_ITEMS).astype(np.int32)
    return states, items


@pytest.mark.parametrize("mode", ["supervised", "sqn", "sac"])
def test_every_mode_learns_a_planted_sequence_and_exports_with_parity(mode, tmp_path):
    states, items = _planted()
    rewards = np.ones(len(items), dtype=np.float32)
    last = np.random.default_rng(1).random(len(items)) < 0.3
    fit = fit_sqn(
        N_ITEMS,
        states,
        items,
        rewards,
        last,
        {**SMALL, "mode": mode, "epochs": 6},
        label=mode,
        verbose=False,
        device="cpu",
    )
    assert fit.report["parity_max_abs_diff"] < 1e-4
    test_states, test_items = _planted(400, seed=9)
    ranks = pe.target_ranks(
        pe.serving_score_fn(fit.model), test_states, test_items.astype(np.int64), exclude_seen=False
    )
    assert (ranks == 0).mean() > 0.95
    assert (fit.q_model is None) == (mode == "supervised")
    # the exported model is an ordinary registry model: save, load by class name, same scores
    fit.model.save(tmp_path / mode)
    again = load_model(tmp_path / mode)
    fn_a, fn_b = pe.serving_score_fn(fit.model), pe.serving_score_fn(again)
    assert np.allclose(fn_a(test_states[:20]), fn_b(test_states[:20]), atol=1e-6)
    assert type(again).__name__ == "SequenceEncoderModel"
    # scores for an empty history are zeros in the serving class and real numbers from the raw encoder
    empty = np.full((1, 4), -1)
    assert not fn_a(empty).any() and pe.encoder_score_fn(fit.model)(empty).any()


def test_the_reward_changes_what_sac_recommends_and_not_what_the_supervised_model_does():
    """After item 0 the log continues with item 1 or item 2 equally often. Item 1 pays 5, item 2 pays
    0.05. The supervised model has no reason to prefer either; the Q-weighted actor prefers item 1,
    and prefers item 2 when the rewards are swapped."""
    rng = np.random.default_rng(0)
    n = 4000
    states = np.zeros((n, 4), dtype=np.int32)
    items = rng.integers(1, 3, n).astype(np.int32)
    last = np.ones(n, dtype=bool)
    probe = np.zeros((1, 4), dtype=np.int32)

    def preference(mode: str, rewards: np.ndarray) -> float:
        params = {**SMALL, "mode": mode, "epochs": 8, "warmup_steps": 100}
        fit = fit_sqn(
            N_ITEMS,
            states,
            items,
            rewards.astype(np.float32),
            last,
            params,
            label=mode,
            verbose=False,
            device="cpu",
        )
        s = pe.serving_score_fn(fit.model)(probe)[0]
        return float(s[1] - s[2])

    pays_one = np.where(items == 1, 5.0, 0.05)
    pays_two = np.where(items == 2, 5.0, 0.05)
    assert abs(preference("supervised", pays_one)) < 0.5
    assert preference("sac", pays_one) > 1.5
    assert preference("sac", pays_two) < -1.5


def test_the_lagrange_multiplier_rises_only_while_the_constraint_is_violated():
    states, items = _planted(800)
    rewards = np.ones(len(items), dtype=np.float32)
    bonus = np.ones(len(items), dtype=np.float32)
    last = np.zeros(len(items), dtype=bool)
    params = {**SMALL, "mode": "sac", "epochs": 3}

    def run(measured: float) -> list[float]:
        dual = Dual(floor=0.6, measure=lambda fn: measured, step=5.0)
        fit = fit_sqn(
            N_ITEMS, states, items, rewards, last, params, bonus=bonus, dual=dual, verbose=False, device="cpu"
        )
        return [h["lam"] for h in fit.report["history"]] + [fit.report["final_lambda"]]

    assert run(0.4) == pytest.approx([0.0, 1.0, 2.0, 3.0])  # 5 * (0.6 - 0.4) per epoch
    assert run(0.9) == [0.0, 0.0, 0.0, 0.0]  # satisfied: the multiplier stays at zero


def test_fit_models_in_process_and_in_a_worker_return_the_same_kind_of_model():
    states, items = _planted(1200)
    data = {
        "state": states,
        "item": items,
        "last": np.zeros(len(items), dtype=bool),
        "reward": np.ones(len(items), dtype=np.float32),
        "val_state": states[:200],
        "val_item": items[:200].astype(np.int64),
    }
    spec = {
        "label": "m",
        "params": {**SMALL, "mode": "sqn", "epochs": 3},
        "reward": "reward",
        "validate": True,
    }
    for isolate in (False, True):
        fitted = jobs.fit_models(N_ITEMS, data, [spec], isolate=isolate, device="cpu")["m"]
        assert fitted.report["parity_max_abs_diff"] < 1e-4
        assert fitted.q_model is not None
        assert len(fitted.report["history"]) == 3 and fitted.report["history"][-1]["val"] > 0.5
        assert pe.serving_score_fn(fitted.model)(states[:5]).shape == (5, N_ITEMS)


def test_a_kept_job_folder_outlives_a_failure_and_its_models_are_not_trained_again(tmp_path, monkeypatch):
    import json

    states, items = _planted(1200)
    data = {
        "state": states,
        "item": items,
        "last": np.zeros(len(items), dtype=bool),
        "reward": np.ones(len(items), dtype=np.float32),
        "val_state": states[:200],
        "val_item": items[:200].astype(np.int64),
    }
    spec = {
        "label": "m",
        "params": {**SMALL, "mode": "sqn", "epochs": 2},
        "reward": "reward",
        "validate": True,
    }
    keep = tmp_path / "jobs" / "cell"
    load = jobs._load

    def fails(job_dir, labels):
        raise AssertionError("stopped after the fits")

    monkeypatch.setattr(jobs, "_load", fails)
    with pytest.raises(AssertionError, match="stopped after the fits"):
        jobs.fit_models(N_ITEMS, data, [spec], device="cpu", keep_dir=keep)
    saved = json.loads(
        (keep / "models" / "m.report.json").read_text(encoding="utf-8")
    )  # the fit is still there

    monkeypatch.setattr(jobs, "_load", load)
    fitted = jobs.fit_models(N_ITEMS, data, [spec], device="cpu", keep_dir=keep)["m"]
    assert fitted.report["seconds"] == saved["seconds"]  # read back, not trained a second time
    assert fitted.report["parity_max_abs_diff"] < 1e-4
    assert not keep.exists()  # removed once everything was loaded and checked

    # a folder left by another job (other data here) is not mistaken for this one's
    monkeypatch.setattr(jobs, "_load", fails)
    with pytest.raises(AssertionError):
        jobs.fit_models(N_ITEMS, data, [spec], device="cpu", keep_dir=keep)
    stale = (keep / "models" / "m.report.json").stat().st_mtime_ns
    monkeypatch.setattr(jobs, "_load", load)
    other = {**data, "reward": np.full(len(items), 2.0, dtype=np.float32)}
    jobs.fit_models(N_ITEMS, other, [spec], device="cpu", keep_dir=keep)
    assert not keep.exists() and stale  # it ran: the stale folder was cleared and trained anew


def test_on_a_gpu_the_reference_is_the_exact_network_and_cudnn_runs_at_full_precision():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    states, items = _planted()
    fit = fit_sqn(
        N_ITEMS,
        states,
        items,
        np.ones(len(items), dtype=np.float32),
        np.zeros(len(items), dtype=bool),
        {**SMALL, "mode": "sqn", "epochs": 3},
        label="gpu",
        verbose=False,
        device="cuda",
    )
    assert torch.backends.cudnn.allow_tf32 is False
    # with the reference taken on a card with TF32 this difference was 4.5e-4 of the score scale
    scale = max(1.0, float(np.abs(fit.reference).max()))
    assert fit.report["parity_max_abs_diff"] < 2e-5 * scale
