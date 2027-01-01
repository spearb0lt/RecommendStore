"""R2: a sequence backbone with a supervised head and a Q-head (SQN and SAC). Needs PyTorch.

Xin, Karatzoglou, Arapakis, Jose, "Self-Supervised Reinforcement Learning for Recommender Systems",
SIGIR 2020 (arXiv 2006.05779). Checked against the paper and the authors' released code (`GRU_TH.py`,
`GRU_AC.py` in the RL4REC archive linked from the paper) on 2026-12-25.

The data are logged interactions (s_t, a_t, r_t, s_t+1): the state is the items before the click, the
action is the clicked item, the reward comes from a preset (`reco.rl.rewards`).

    supervised   L_s = cross-entropy of the next item (their eq. 1). The plain sequence model.
    sqn          L = L_s + L_q, L_q = 1/2 (r + gamma * Q'(s_t+1, argmax_a Q(s_t+1, a)) - Q(s_t, a_t))^2
                 (eq. 3 and 4, Algorithm 1). Double Q-learning with two full copies of the network:
                 a coin flip per batch picks the copy that is updated; that copy selects the next
                 action and the other one evaluates it. There is no lagging target network. The target
                 is r alone on the last interaction of a session. The factor 1/2 is the released
                 code's (trfl.double_qlearning); the paper prints the squared error without it.
    sac          L = mean(stop_gradient(Q(s_t, a_t)) * L_s) + L_q after `warmup_steps` steps of SQN
                 training (eq. 5, Algorithm 2). The released code minimises exactly this; the paper's
                 Algorithm 2 prints L_A + L_s. The paper gives no warm-up length; the code uses
                 15,000 steps for the GRU on RetailRocket.

Recommendations come from the supervised head in all three (as in the paper). The Q-head is exported
as a second model so its ranking can be inspected; it is not what is served.

Choices of this implementation that are not in the paper:
- `normalize_weights` (default True for the reward presets): the SAC weights are clamped at zero and
  divided by their batch mean, so presets whose rewards live on different scales train at the same
  effective learning rate. Set False for the paper's form.
- targets are computed with dropout switched off.
- `head="tied"` scores with the item embedding table instead of a separate output layer; that is the
  GRU4Rec of `reco.train.sequential`, used as the tuned baseline.
- the constrained preset: reward = base + lambda * bonus, with lambda raised after every epoch by
  `dual.step * (dual.floor - measure)` and kept non-negative, where `measure` is the intra-list
  diversity of the model's own top-K lists on validation states (dual ascent on a Lagrangian).

What is exported is what is evaluated and served: `SequenceEncoderModel` (ONNX encoder plus the head's
weight matrix and bias), with a parity check against the PyTorch scores.
"""

from __future__ import annotations

import copy
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from reco.models.base import HistoryBatch
from reco.models.onnx_models import SequenceEncoderModel
from reco.train.common import log, pick_device, seed_everything
from reco.train.export import assert_parity, export_onnx
from reco.train.sequential import _LastPosition, build_encoder

MODES = ("supervised", "sqn", "sac")

SQN_DEFAULTS: dict[str, Any] = {
    "arch": "gru4rec",
    "d": 64,
    "hidden": 64,
    "n_layers": 1,
    "n_heads": 1,
    "ff_mult": 2,
    "dropout": 0.1,
    "max_len": 10,
    "head": "dense",
    "mode": "sqn",
    "gamma": 0.5,
    "lr": 5e-3,
    "weight_decay": 0.0,
    "batch_size": 256,
    "epochs": 5,
    "warmup_steps": 0,
    "normalize_weights": True,
}

ScoreFn = Callable[[np.ndarray], np.ndarray]


@dataclass
class Dual:
    """The Lagrangian of the constrained preset: hold `measure(score_fn)` at or above `floor`."""

    floor: float
    measure: Callable[[ScoreFn], float]
    step: float = 5.0
    lam0: float = 0.0
    lam_max: float = 50.0


@dataclass
class SQNFit:
    model: SequenceEncoderModel  # the supervised (policy) head: what is served
    q_model: SequenceEncoderModel | None  # the same encoder with the Q-head as the item side
    report: dict[str, Any] = field(default_factory=dict)
    check_states: np.ndarray | None = None  # states the PyTorch reference scores were computed on
    reference: np.ndarray | None = None  # PyTorch scores of the policy head on `check_states`


class SQNNet(nn.Module):
    def __init__(self, n_items: int, p: dict[str, Any]) -> None:
        super().__init__()
        self.encoder = build_encoder(p["arch"], n_items, p)
        self.tied = p["head"] == "tied"
        self.out = None if self.tied else nn.Linear(p["d"], n_items)
        self.q = nn.Linear(p["d"], n_items) if p["mode"] != "supervised" else None

    def state(self, seq: torch.Tensor) -> torch.Tensor:
        return self.encoder.hidden(seq)[:, -1]

    def logits(self, s: torch.Tensor) -> torch.Tensor:
        if self.tied:
            return s @ self.encoder.item_emb.weight[1:].T
        return self.out(s)

    def qvalues(self, s: torch.Tensor) -> torch.Tensor:
        assert self.q is not None, "a supervised model has no Q-head"
        return self.q(s)


def to_sequences(states: np.ndarray, max_len: int) -> np.ndarray:
    """[n, L] item ids with -1 padding on the left -> [n, max_len] ids + 1 with 0 padding."""
    states = np.asarray(states)
    seq = np.zeros((len(states), max_len), dtype=np.int64)
    take = min(max_len, states.shape[1])
    seq[:, max_len - take :] = states[:, states.shape[1] - take :].astype(np.int64) + 1
    return seq


def sqn_losses(
    main: SQNNet,
    other: SQNNet,
    seq: torch.Tensor,
    item: torch.Tensor,
    reward: torch.Tensor,
    next_seq: torch.Tensor,
    done: torch.Tensor,
    gamma: float,
    weight_actor: bool,
    normalize_weights: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The loss of one batch for the copy being updated, and its parts.

    `weight_actor=False` is SQN (L_s + L_q); `True` is SAC (stop_gradient(Q) * L_s + L_q).
    """
    # Dropout is off for the target only. Both copies go back to the mode they came in: the copy
    # that evaluates this batch is the one updated in another, and left in evaluation mode it would
    # be trained without dropout from then on (a cuDNN GRU refuses the backward pass outright).
    modes = [(net, net.training) for net in (main, other)]
    with torch.no_grad():
        main.eval()
        other.eval()
        a_star = main.qvalues(main.state(next_seq)).argmax(dim=1, keepdim=True)
        q_next = other.qvalues(other.state(next_seq)).gather(1, a_star).squeeze(1)
        target = reward + gamma * (1.0 - done) * q_next
    for net, was_training in modes:
        net.train(was_training)
    s = main.state(seq)
    q_sa = main.qvalues(s).gather(1, item.unsqueeze(1)).squeeze(1)
    q_loss = 0.5 * (target - q_sa).pow(2).mean()
    ce = F.cross_entropy(main.logits(s), item, reduction="none")
    if weight_actor:
        w = q_sa.detach()
        if normalize_weights:
            w = w.clamp(min=0.0)
            w = w / w.mean().clamp(min=1e-8)
        actor = (w * ce).mean()
    else:
        actor = ce.mean()
    return actor + q_loss, {"ce": ce.mean().detach(), "q_loss": q_loss.detach(), "q_sa": q_sa.mean().detach()}


def _torch_score_fn(net: SQNNet, max_len: int, dev: torch.device, head: str = "policy") -> ScoreFn:
    def fn(states: np.ndarray) -> np.ndarray:
        seq = torch.from_numpy(to_sequences(states, max_len)).to(dev)
        was_training = net.training
        net.eval()
        with torch.no_grad():
            s = net.state(seq)
            out = net.logits(s) if head == "policy" else net.qvalues(s)
        net.train(was_training)
        return out.float().cpu().numpy()

    return fn


def parity(model: SequenceEncoderModel, check_states: np.ndarray, reference: np.ndarray) -> float:
    """Largest difference between the exported model's scores and the PyTorch reference; raises when
    it exceeds 1e-4 of the score scale. NumPy and ONNX Runtime only, so it can run without torch."""
    max_len = int(model.params["max_len"])
    batch = HistoryBatch(items=[row[row >= 0].astype(np.int32)[-max_len:] for row in check_states])
    return assert_parity(reference, model.score(batch), f"{model.name} ONNX export")


def export(
    net: SQNNet,
    label: str,
    params: dict[str, Any],
    check_states: np.ndarray | None = None,
    check_parity: bool = True,
) -> tuple[
    SequenceEncoderModel, SequenceEncoderModel | None, float | None, np.ndarray | None, np.ndarray | None
]:
    """Export the encoder to ONNX and wrap each head as a serving model.

    Returns (policy model, Q model or None, parity difference or None, check states, reference
    scores). With `check_parity=False` ONNX Runtime is not started here; the caller compares the
    exported model against the returned reference (`parity`), which is what a training worker does.
    """
    max_len = int(params["max_len"])
    dev = next(net.parameters()).device
    was_training = net.training
    cpu = net.cpu().eval()
    reference = None
    if check_states is not None and len(check_states):
        # The reference is computed on the CPU: it has to be the network's exact float32 arithmetic.
        # On a GPU that has TF32 (RTX 30 series and later) cuDNN runs a GRU with a 10-bit mantissa
        # by default, and scores computed there differ from the exported model by about 0.05% of
        # their scale, which is a property of the card and not a fault of the export.
        check_states = check_states[(check_states >= 0).any(axis=1)]
        reference = _torch_score_fn(cpu, max_len, torch.device("cpu"))(check_states)
    if cpu.tied:
        item_emb, bias = cpu.encoder.item_emb.weight[1:].detach().numpy().copy(), None
    else:
        item_emb, bias = cpu.out.weight.detach().numpy().copy(), cpu.out.bias.detach().numpy().copy()
    serve_params = {k: v for k, v in params.items() if k != "arch"}
    with tempfile.TemporaryDirectory() as tmp:
        onnx_path = export_onnx(
            _LastPosition(cpu.encoder),
            torch.zeros(2, max_len, dtype=torch.long),
            Path(tmp) / "encoder.onnx",
            "seq",
            "user",
        )
        model = SequenceEncoderModel(label=label, family="sequential", arch=params["arch"], **serve_params)
        model.attach(onnx_path, item_emb, bias)
        q_model = None
        if cpu.q is not None:
            q_model = SequenceEncoderModel(
                label=f"{label}_q", family="sequential", arch=params["arch"], **serve_params
            )
            q_model.attach(
                onnx_path, cpu.q.weight.detach().numpy().copy(), cpu.q.bias.detach().numpy().copy()
            )
    diff = None
    if check_parity and reference is not None and check_states is not None and len(check_states):
        diff = parity(model, check_states, reference)
    net.to(dev).train(was_training)
    return model, q_model, diff, check_states, reference


def fit_sqn(
    n_items: int,
    states: np.ndarray,
    items: np.ndarray,
    rewards: np.ndarray,
    last: np.ndarray,
    params: dict[str, Any] | None = None,
    *,
    bonus: np.ndarray | None = None,
    dual: Dual | None = None,
    validate: Callable[[ScoreFn], float] | None = None,
    patience: int | None = None,
    label: str = "sqn",
    device: str | None = None,
    seed: int = 0,
    max_seconds: float | None = None,
    verbose: bool = True,
    check_parity: bool = True,
) -> SQNFit:
    """Train on logged interactions and return the exported serving models.

    states   [n, L] item ids before each click, -1 padded on the left
    items    [n] clicked item
    rewards  [n] reward of the interaction under the preset
    last     [n] True on the last interaction of a session (no bootstrap)
    bonus    [n] with `dual`: the term whose weight lambda is learned
    validate called after every epoch with a score function over states; with `patience` the best
             epoch's weights are kept and training stops after that many epochs without improvement
    """
    p = {**SQN_DEFAULTS, **(params or {})}
    assert p["mode"] in MODES, f"mode must be one of {MODES}"
    seed_everything(seed)
    dev = pick_device(device)
    # Full float32 in cuDNN, so that a fit on a card with TF32 (on by default there) and a fit on a
    # card without it, or on a CPU, are the same computation up to rounding. Measured on an RTX 3050
    # (2027-01-01): a GRU's scores differ from the CPU's by 4.5e-4 of their scale with TF32 and by
    # 3.5e-6 without.
    torch.backends.cudnn.allow_tf32 = False
    max_len = int(p["max_len"])
    n = len(items)
    seq = torch.from_numpy(to_sequences(states, max_len)).to(dev)
    nxt = np.empty_like(states)
    nxt[:, :-1], nxt[:, -1] = states[:, 1:], items
    next_seq = torch.from_numpy(to_sequences(nxt, max_len)).to(dev)
    item_t = torch.from_numpy(np.asarray(items, dtype=np.int64)).to(dev)
    base_reward = torch.from_numpy(np.asarray(rewards, dtype=np.float32)).to(dev)
    bonus_t = None if bonus is None else torch.from_numpy(np.asarray(bonus, dtype=np.float32)).to(dev)
    done_t = torch.from_numpy(np.asarray(last, dtype=np.float32)).to(dev)

    rl = p["mode"] != "supervised"
    nets = [SQNNet(n_items, p).to(dev) for _ in range(2 if rl else 1)]
    opts = [
        torch.optim.Adam(m.parameters(), lr=float(p["lr"]), weight_decay=float(p["weight_decay"]))
        for m in nets
    ]
    rng = np.random.default_rng(seed)
    lam = float(dual.lam0) if dual is not None else 0.0
    score_fn = _torch_score_fn(nets[0], max_len, dev)
    history: list[dict[str, Any]] = []
    best: tuple[float, int, list[dict[str, torch.Tensor]]] | None = None
    stale, step, t0 = 0, 0, time.time()
    bs = int(p["batch_size"])
    for epoch in range(1, int(p["epochs"]) + 1):
        for m in nets:
            m.train()
        order = torch.from_numpy(rng.permutation(n)).to(dev)
        sums = {"loss": 0.0, "ce": 0.0, "q_loss": 0.0, "q_sa": 0.0}
        batches = 0
        for start in range(0, n, bs):
            rows = order[start : start + bs]
            if rl:
                which = int(rng.integers(2))
                main, other, opt = nets[which], nets[1 - which], opts[which]
                r = base_reward[rows] if bonus_t is None else base_reward[rows] + lam * bonus_t[rows]
                weight_actor = p["mode"] == "sac" and step >= int(p["warmup_steps"])
                loss, parts = sqn_losses(
                    main,
                    other,
                    seq[rows],
                    item_t[rows],
                    r,
                    next_seq[rows],
                    done_t[rows],
                    float(p["gamma"]),
                    weight_actor,
                    bool(p["normalize_weights"]),
                )
            else:
                main, opt = nets[0], opts[0]
                ce = F.cross_entropy(main.logits(main.state(seq[rows])), item_t[rows])
                loss, parts = ce, {"ce": ce.detach()}
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(main.parameters(), 5.0)
            opt.step()
            with torch.no_grad():
                main.encoder.item_emb.weight[0].zero_()
            step += 1
            batches += 1
            sums["loss"] += float(loss.detach())
            for key, value in parts.items():
                sums[key] += float(value)
        entry: dict[str, Any] = {
            "epoch": epoch,
            **{k: round(v / max(batches, 1), 5) for k, v in sums.items()},
        }
        if dual is not None:
            measured = float(dual.measure(score_fn))
            entry.update(lam=round(lam, 4), constraint=round(measured, 4))
            lam = float(np.clip(lam + dual.step * (dual.floor - measured), 0.0, dual.lam_max))
        stop = False
        if validate is not None:
            value = float(validate(score_fn))
            entry["val"] = round(value, 6)
            if best is None or value > best[0]:
                best = (
                    value,
                    epoch,
                    [copy.deepcopy({k: v.detach().cpu() for k, v in m.state_dict().items()}) for m in nets],
                )
                stale = 0
            else:
                stale += 1
                stop = patience is not None and stale >= patience
        entry["seconds"] = round(time.time() - t0, 1)
        history.append(entry)
        if verbose:
            log(f"{label} epoch {epoch}: " + ", ".join(f"{k}={v}" for k, v in entry.items() if k != "epoch"))
        if not np.isfinite(entry["loss"]):
            raise FloatingPointError(f"{label}: loss became {entry['loss']} at epoch {epoch}")
        if stop or (max_seconds is not None and time.time() - t0 > max_seconds):
            break
    best_epoch = len(history)
    if best is not None and patience is not None:
        best_epoch = best[1]
        for m, state in zip(nets, best[2], strict=True):
            m.load_state_dict(state)
    for m in nets:
        m.eval()
    check = np.asarray(states[: min(64, n)])
    model, q_model, diff, check, reference = export(nets[0], label, p, check, check_parity)
    report = {
        "label": label,
        "mode": p["mode"],
        "params": {k: v for k, v in p.items()},
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val": None if best is None else best[0],
        "steps": step,
        "history": history,
        "seconds": round(time.time() - t0, 1),
        "device": str(dev),
        "parity_max_abs_diff": diff,
        "final_lambda": lam if dual is not None else None,
        "n_interactions": int(n),
    }
    model.meta.update(training=report)
    if q_model is not None:
        q_model.meta.update(training={"label": label, "head": "q"})
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return SQNFit(model, q_model, report, check, reference)
