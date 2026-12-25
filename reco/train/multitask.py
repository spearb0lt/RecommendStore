"""Model 19: the multi-task ranker. Embeddings -> DCN-V2 cross layers -> MMoE -> one tower per stage,
tied together by an ESMM-style probability chain. PyTorch; the served form is ONNX
(`reco.rank.multitask.MultiTaskScorer`).

Formulas, each checked against the paper named (see docs/multitask-ranker.md for what was read):

  cross layer (DCN-V2, Wang et al., WWW 2021, arXiv 2008.13535, Eq. 1)

      x_{l+1} = x_0 * (W_l x_l + b_l) + x_l          * is the element-wise product

      x_0 is the concatenation of the feature embeddings and the normalised dense features. The
      full-rank form is used (the input is under 100 wide, so the low-rank mixture of Eq. 3 would save
      nothing). Structure: "stacked", the cross network feeds the deep network (here the experts).

  shared bottom (MMoE, Ma et al., KDD 2018)

      f^k(h) = sum_i g^k(h)_i f_i(h)        g^k(h) = softmax(W_gk h)        y_k = t^k(f^k(h))

      f_i are the experts (small MLPs shared by all tasks), g^k is one gate per task (a linear map
      followed by a softmax, so the weights of a task sum to 1) and t^k is the task's tower. The
      KDD paper itself could not be fetched (the publisher refused the request), so this form was
      not read in the primary source. It was read in Zhao et al., "Recommending What Video to Watch
      Next", RecSys 2019, Eq. 1 and Eq. 2, a paper from the same group that restates the MMoE layer:
      "The gating networks are simply linear transformations of the input with a softmax layer."
      As there, the gates and experts read a shared hidden layer (here the cross network's output).

  probability chain and loss (ESMM, Ma et al., SIGIR 2018, arXiv 1804.07931, Eq. 1 and Eq. 3)

      pCTCVR = pCTR * pCVR
      L = sum_i l(y_i, f_ctr(x_i)) + sum_i l(y_i & z_i, f_ctr(x_i) * f_cvr(x_i))

      Both sums run over all impressions and l is the cross-entropy; there is no loss on the
      conversion tower alone. Here the same construction is applied once more for a three-stage
      funnel: tower k estimates P(stage k | stage k - 1), the prediction for stage k is the product
      of the towers up to k, and every product gets a cross-entropy term over all rows. The paper has
      two stages; the third link is this project's extension of its Eq. 3.

Baselines trained on the same rows (`train_all`): the model without cross layers, the model with a
single expert (a plain shared bottom), one independent MLP per stage trained on all rows, and the
conventional chain in which each conditional model is trained only on the rows that reached the
previous stage (the setting ESMM argues against). The LightGBM baseline is in
`reco.rank.multitask_report` because it needs no torch.

Protocol (the project's rule): fit on TRAIN with early stopping on VAL, refit on TRAIN + VAL for the
chosen number of epochs, score TEST once, export the refitted model.
"""

from __future__ import annotations

import copy
import itertools
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from reco.rank.multitask import ONNX_INPUT, ONNX_OUTPUT, FeatureSpec, StoreItems
from reco.rank.multitask_data import TEST, TRAIN, VAL, FunnelData, write_json
from reco.train.export import assert_parity, export_onnx, onnx_output

DENSE_CLIP = 8.0  # standardised dense features are clipped to +-8 inside the graph


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


@dataclass(frozen=True)
class NetConfig:
    emb_dim: int = 8
    cross_layers: int = 2
    n_experts: int = 4
    expert_dims: tuple[int, ...] = (64, 32)
    tower_dims: tuple[int, ...] = (16,)
    dropout: float = 0.0
    chain: bool = True  # False: every tower is an independent probability (no ESMM product)


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 30
    batch_size: int = 2048
    lr: float = 2e-3
    weight_decay: float = 1e-6
    patience: int = 3
    seed: int = 0
    device: str | None = None  # None: cuda when available
    threads: int = 4  # CPU threads


def pick_device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------------------
# the network
# --------------------------------------------------------------------------------------


def mlp(dims: tuple[int, ...], dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    for a, b in itertools.pairwise(dims):
        layers += [nn.Linear(a, b), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class FeatureInput(nn.Module):
    """x [B, C + D] -> x_0 [B, C * emb_dim + D]: embeddings of the codes, then standardised dense
    features. One embedding table holds every field; `offsets` moves each field to its own rows."""

    def __init__(self, cardinalities: tuple[int, ...], n_dense: int, emb_dim: int) -> None:
        super().__init__()
        self.n_cat = len(cardinalities)
        self.n_dense = n_dense
        self.emb = nn.Embedding(max(int(sum(cardinalities)), 1), emb_dim)
        nn.init.normal_(self.emb.weight, std=0.05)
        offsets = np.concatenate([[0], np.cumsum(cardinalities)[:-1]]) if self.n_cat else np.zeros(0)
        self.register_buffer("offsets", torch.as_tensor(offsets, dtype=torch.long))
        self.register_buffer("mean", torch.zeros(n_dense))
        self.register_buffer("std", torch.ones(n_dense))
        self.out_dim = self.n_cat * emb_dim + n_dense

    def set_scaling(self, dense: np.ndarray) -> None:
        """Mean and spread of the dense features, from the rows the model is about to be fitted on."""
        if self.n_dense == 0 or len(dense) == 0:
            return
        self.mean.copy_(torch.as_tensor(dense.mean(axis=0), dtype=torch.float32))
        self.std.copy_(torch.as_tensor(np.maximum(dense.std(axis=0), 1e-6), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = []
        if self.n_cat:
            codes = x[:, : self.n_cat].long() + self.offsets
            parts.append(self.emb(codes).flatten(1))
        if self.n_dense:
            dense = (x[:, self.n_cat :] - self.mean) / self.std
            parts.append(dense.clamp(-DENSE_CLIP, DENSE_CLIP))
        return torch.cat(parts, dim=1)


class CrossLayer(nn.Module):
    """DCN-V2 Eq. (1): x_{l+1} = x_0 * (W_l x_l + b_l) + x_l."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, x0: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return x0 * self.linear(x) + x


class MMoE(nn.Module):
    """Experts shared by all tasks and one softmax gate per task."""

    def __init__(
        self, dim_in: int, n_experts: int, expert_dims: tuple[int, ...], n_tasks: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.n_experts, self.n_tasks = n_experts, n_tasks
        self.experts = nn.ModuleList(mlp((dim_in, *expert_dims), dropout) for _ in range(n_experts))
        self.gates = nn.Linear(dim_in, n_tasks * n_experts, bias=False)
        self.out_dim = expert_dims[-1] if expert_dims else dim_in

    def gate_weights(self, h: torch.Tensor) -> torch.Tensor:
        """[B, T, E]; each task's weights over the experts sum to 1."""
        return torch.softmax(self.gates(h).view(-1, self.n_tasks, self.n_experts), dim=-1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        experts = torch.stack([f(h) for f in self.experts], dim=1)  # [B, E, d]
        return torch.bmm(self.gate_weights(h), experts)  # [B, T, d]


class MultiTaskNet(nn.Module):
    """`logits(x)` gives one logit per tower; `forward(x)` gives [B, 2T]: the probabilities over the
    entry space (the chain products when `cfg.chain`), then the towers' own probabilities."""

    def __init__(self, cardinalities: tuple[int, ...], n_dense: int, n_tasks: int, cfg: NetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_tasks = n_tasks
        self.input = FeatureInput(tuple(cardinalities), n_dense, cfg.emb_dim)
        d = self.input.out_dim
        self.cross = nn.ModuleList(CrossLayer(d) for _ in range(cfg.cross_layers))
        self.mmoe = MMoE(d, cfg.n_experts, cfg.expert_dims, n_tasks, cfg.dropout)
        self.towers = nn.ModuleList(
            nn.Sequential(
                *mlp((self.mmoe.out_dim, *cfg.tower_dims), cfg.dropout),
                nn.Linear(cfg.tower_dims[-1] if cfg.tower_dims else self.mmoe.out_dim, 1),
            )
            for _ in range(n_tasks)
        )

    def bottom(self, x: torch.Tensor) -> torch.Tensor:
        """The input after the cross network: what the experts and the gates read."""
        x0 = self.input(x)
        h = x0
        for layer in self.cross:
            h = layer(x0, h)
        return h

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        shared = self.mmoe(self.bottom(x))
        return torch.cat([tower(shared[:, k]) for k, tower in enumerate(self.towers)], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conditional = torch.sigmoid(self.logits(x))
        if not self.cfg.chain:
            return torch.cat([conditional, conditional], dim=1)
        columns = [conditional[:, 0]]
        for k in range(1, self.n_tasks):
            columns.append(columns[-1] * conditional[:, k])
        return torch.cat([torch.stack(columns, dim=1), conditional], dim=1)


def build(spec: FeatureSpec, cfg: NetConfig, n_tasks: int | None = None) -> MultiTaskNet:
    return MultiTaskNet(spec.cardinalities, spec.n_dense, n_tasks or len(spec.tasks), cfg)


# --------------------------------------------------------------------------------------
# losses
# --------------------------------------------------------------------------------------


def chain_log_probs(logits: torch.Tensor) -> torch.Tensor:
    """log of the chain products: log p_k = sum_{j <= k} log sigmoid(z_j)."""
    return torch.cumsum(F.logsigmoid(logits), dim=1)


def esmm_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """ESMM Eq. (3), one cross-entropy term per stage, all on the entire space:
    mean over rows of sum_k l(y_k, prod_{j <= k} sigmoid(z_j)). Computed from log-probabilities."""
    log_p = chain_log_probs(logits)
    log_not_p = torch.log(-torch.expm1(log_p.clamp(max=-1e-7)))
    return -(y * log_p + (1.0 - y) * log_not_p).sum(dim=1).mean()


def independent_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Plain binary cross-entropy per tower, summed over towers (no chain)."""
    return F.binary_cross_entropy_with_logits(logits, y, reduction="none").sum(dim=1).mean()


# --------------------------------------------------------------------------------------
# fitting
# --------------------------------------------------------------------------------------


@torch.no_grad()
def predict(net: MultiTaskNet, x: np.ndarray, device: torch.device, batch: int = 65_536) -> np.ndarray:
    """forward() over the rows, [n, 2T] float32."""
    net.eval()
    out = np.empty((len(x), 2 * net.n_tasks), dtype=np.float32)
    for start in range(0, len(x), batch):
        part = torch.from_numpy(np.ascontiguousarray(x[start : start + batch])).to(device)
        out[start : start + batch] = net(part).cpu().numpy()
    return out


def fit(
    net: MultiTaskNet,
    x: np.ndarray,
    y: np.ndarray,
    cfg: TrainConfig,
    val: tuple[np.ndarray, np.ndarray] | None = None,
    epochs: int | None = None,
    label: str = "model",
) -> dict[str, Any]:
    """Train `net` on (x, y). With `val`, stop after `cfg.patience` epochs without a lower validation
    loss and restore the best weights; without it, run exactly `epochs` epochs (the refit).

    The loss is `esmm_loss` when the net chains its towers, `independent_loss` otherwise. The
    validation loss is the same loss on the validation rows.
    """
    device = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)
    net.to(device)
    net.input.set_scaling(x[:, net.input.n_cat :])
    loss_fn = esmm_loss if net.cfg.chain else independent_loss
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device)
    yt = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)).to(device)
    if val is not None:
        xv = torch.from_numpy(np.ascontiguousarray(val[0], dtype=np.float32)).to(device)
        yv = torch.from_numpy(np.ascontiguousarray(val[1], dtype=np.float32)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator().manual_seed(cfg.seed)
    n = len(xt)
    max_epochs = int(epochs if epochs is not None else cfg.epochs)
    history: list[dict[str, float]] = []
    best, best_epoch, best_state, stale = float("inf"), 0, None, 0
    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        net.train()
        order = torch.randperm(n, generator=gen).to(device)
        total = 0.0
        for start in range(0, n, cfg.batch_size):
            idx = order[start : start + cfg.batch_size]
            loss = loss_fn(net.logits(xt[idx]), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        entry = {"epoch": epoch, "loss": total / max(n, 1)}
        if not np.isfinite(entry["loss"]):
            raise FloatingPointError(f"{label}: loss became {entry['loss']} at epoch {epoch}")
        if val is not None:
            net.eval()
            with torch.no_grad():
                parts = [
                    float(loss_fn(net.logits(xv[s : s + 65_536]), yv[s : s + 65_536]))
                    * len(xv[s : s + 65_536])
                    for s in range(0, len(xv), 65_536)
                ]
            entry["val"] = sum(parts) / max(len(xv), 1)
            if entry["val"] < best - 1e-7:
                best, best_epoch, stale = entry["val"], epoch, 0
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
            else:
                stale += 1
        history.append(entry)
        if val is not None and stale >= cfg.patience:
            break
    if val is not None and best_state is not None:
        net.load_state_dict(best_state)
    else:
        best_epoch = len(history)
    net.eval()
    seconds = time.time() - t0
    tail = f" best val {best:.5f} at epoch {best_epoch}" if val is not None else ""
    log(f"{label}: {len(history)} epochs on {n:,} rows in {seconds:.0f}s ({device.type}){tail}")
    return {
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val": None if val is None else best,
        "history": history,
        "seconds": round(seconds, 1),
        "device": device.type,
        "rows": n,
    }


def tune_then_refit(
    make: Any, data: FunnelData, columns: list[int], cfg: TrainConfig, label: str, parent: int | None = None
) -> tuple[MultiTaskNet, np.ndarray, dict[str, Any]]:
    """Fit on TRAIN with early stopping on VAL, then refit a fresh net on TRAIN + VAL for the chosen
    number of epochs. Returns the refitted net, its forward() over ALL rows, and the two fit reports.

    `columns` are the label columns the net predicts. `parent` restricts the fitting rows to those
    where that label column is 1 (the conventional conditional model); prediction still covers all rows.
    """
    keep = np.ones(len(data), dtype=bool) if parent is None else data.y[:, parent] > 0
    tr = np.flatnonzero((data.split == TRAIN) & keep)
    va = np.flatnonzero((data.split == VAL) & keep)
    both = np.flatnonzero((data.split != TEST) & keep)
    y = data.y[:, columns].astype(np.float32)
    device = pick_device(cfg.device)

    def seeded() -> MultiTaskNet:
        torch.manual_seed(cfg.seed)  # the initial weights follow the seed, whatever ran before
        return make()

    tuned = fit(seeded(), data.x[tr], y[tr], cfg, val=(data.x[va], y[va]), label=f"{label} (train)")
    net = seeded()
    refit = fit(
        net,
        data.x[both],
        y[both],
        cfg,
        epochs=max(tuned["best_epoch"], 1),
        label=f"{label} (train+val)",
    )
    return net, predict(net, data.x, device), {"tune": tuned, "refit": refit}


# --------------------------------------------------------------------------------------
# export
# --------------------------------------------------------------------------------------


def export(
    net: MultiTaskNet, spec: FeatureSpec, out_dir: Path, items: StoreItems | None = None, seed: int = 0
) -> dict[str, Any]:
    """Write model.onnx, spec.json (and items.npz) and check the graph against PyTorch on random rows."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    net = net.cpu().eval()
    mean, std = net.input.mean.numpy(), net.input.std.numpy()
    example = torch.from_numpy(random_rows(spec, 4, seed, mean, std))
    path = export_onnx(net, example, out_dir / "model.onnx", ONNX_INPUT, ONNX_OUTPUT)
    spec.save(out_dir / "spec.json")
    if items is not None:
        items.save(out_dir / "items.npz")
    rows = random_rows(spec, 4096, seed + 1, mean, std)
    with torch.no_grad():
        reference = net(torch.from_numpy(rows)).numpy()
    worst = assert_parity(reference, onnx_output(path, ONNX_INPUT, ONNX_OUTPUT, rows), "multitask", atol=1e-5)
    return {"path": str(path), "parity_max_abs_diff": worst, "parity_rows": len(rows)}


def random_rows(
    spec: FeatureSpec, n: int, seed: int = 0, mean: np.ndarray | None = None, std: np.ndarray | None = None
) -> np.ndarray:
    """Valid feature rows drawn at random: any code of each field, and dense values spread two
    standard deviations around the given means (standard normal scale when none are given)."""
    rng = np.random.default_rng(seed)
    parts = []
    if spec.n_cat:
        parts.append(np.column_stack([rng.integers(0, c, n) for c in spec.cardinalities]))
    if spec.n_dense:
        dense = 2.0 * rng.normal(size=(n, spec.n_dense))
        parts.append(dense if mean is None or std is None else mean + std * dense)
    return np.concatenate(parts, axis=1).astype(np.float32)


# --------------------------------------------------------------------------------------
# the whole comparison
# --------------------------------------------------------------------------------------

SINGLE = NetConfig(cross_layers=0, n_experts=1, chain=False)  # a plain MLP with one output
MODEL_LABELS = {
    "multitask": "Multi-task (cross + MMoE + chain)",
    "no_cross": "Multi-task without cross layers",
    "shared_bottom": "Multi-task with one expert",
    "single_task": "One MLP per stage, all rows",
    "conditional_chain": "Conventional chain (conditional models)",
}


def _fingerprint(data: FunnelData, net_cfg: NetConfig, cfg: TrainConfig) -> str:
    """Identifies a (table, settings) pair, so a cached fit is never reused for another one."""
    import hashlib
    import json

    payload = {
        "spec": data.spec.to_json(),
        "rows": len(data),
        "labels": [int(v) for v in data.y.sum(axis=0)],
        "x": float(np.asarray(data.x, dtype=np.float64).sum()),
        "net": asdict(net_cfg),
        "train": {k: v for k, v in asdict(cfg).items() if k not in ("device", "threads")},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def train_all(
    data: FunnelData,
    net_cfg: NetConfig | None = None,
    cfg: TrainConfig | None = None,
    out_dir: Path | None = None,
    items: StoreItems | None = None,
    models: tuple[str, ...] = tuple(MODEL_LABELS),
    resume: bool = True,
) -> dict[str, Any]:
    """Train the multi-task model and its neural baselines on `data`, score every row once with each
    refitted model, export the multi-task model, and save predictions for the report.

    Writes under `out_dir`: `model/` (ONNX, spec, items), `predictions_torch.npz`, `training.json`,
    and `parts/` with one file per finished fit. With `resume`, a fit whose part file matches this
    table and these settings is read back and not repeated, so an interrupted run continues where it
    stopped. Returns the content of training.json plus the predictions.
    """
    import json

    net_cfg = net_cfg or NetConfig()
    cfg = cfg or TrainConfig()
    torch.set_num_threads(max(1, cfg.threads))
    spec, t = data.spec, data.n_tasks
    every = list(range(t))
    parts = Path(out_dir) / "parts" if out_dir is not None else None
    tag = _fingerprint(data, net_cfg, cfg)
    t0 = time.time()
    exported: dict[str, Any] = {}

    def run(key: str, make: Any, columns: list[int], parent: int | None = None, export_it: bool = False):
        """One tune-then-refit, or its cached result: (forward output over all rows, reports)."""
        nonlocal exported
        if parts is not None and resume and (parts / f"{key}.json").is_file():
            saved = json.loads((parts / f"{key}.json").read_text(encoding="utf-8"))
            ready = not export_it or (Path(out_dir) / "model" / "model.onnx").is_file()
            if saved.get("fingerprint") == tag and ready:
                log(f"{key}: reusing the finished fit in {parts}")
                exported = saved.get("export", exported) if export_it else exported
                with np.load(parts / f"{key}.npz", allow_pickle=False) as z:
                    return z["out"], saved["report"]
        net, out, report = tune_then_refit(make, data, columns, cfg, key, parent)
        info: dict[str, Any] = {}
        if export_it and out_dir is not None:
            info = export(net, spec, Path(out_dir) / "model", items, cfg.seed)
            exported = info
            log(f"exported; largest difference between ONNX and PyTorch {info['parity_max_abs_diff']:.2e}")
        if parts is not None:
            parts.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(parts / f"{key}.npz", out=out)
            write_json(parts / f"{key}.json", {"fingerprint": tag, "report": report, "export": info})
        return out, report

    preds: dict[str, np.ndarray] = {}
    conditional: dict[str, np.ndarray] = {}
    reports: dict[str, Any] = {}
    variants = {
        "multitask": net_cfg,
        "no_cross": replace(net_cfg, cross_layers=0),
        "shared_bottom": replace(net_cfg, n_experts=1),
    }
    for name, variant in variants.items():
        if name not in models:
            continue
        out, reports[name] = run(name, lambda v=variant: build(spec, v), every, export_it=name == "multitask")
        preds[name], conditional[name] = out[:, :t], out[:, t:]

    single: list[np.ndarray] = []
    if "single_task" in models or "conditional_chain" in models:
        reports["single_task"] = {}
        for k, task in enumerate(spec.tasks):
            if k > 0 and "single_task" not in models:
                break
            out, reports["single_task"][task] = run(
                f"single_task_{task}", lambda: build(spec, SINGLE, 1), [k]
            )
            single.append(out[:, 0])
        if "single_task" in models:
            preds["single_task"] = np.column_stack(single)
        else:
            del reports["single_task"]

    if "conditional_chain" in models and t > 1:
        # stage 0 is the same all-rows model; every later stage is fitted on the rows that reached the
        # previous stage and then applied to every row
        reports["conditional_chain"] = {}
        cond = [single[0]]
        for k in range(1, t):
            task = spec.tasks[k]
            out, reports["conditional_chain"][task] = run(
                f"conditional_{task}", lambda: build(spec, SINGLE, 1), [k], parent=k - 1
            )
            cond.append(out[:, 0])
        conditional["conditional_chain"] = np.column_stack(cond)
        preds["conditional_chain"] = np.cumprod(conditional["conditional_chain"], axis=1)

    summary = {
        "source": spec.source,
        "simulated": spec.simulated,
        "tasks": list(spec.tasks),
        "net": asdict(net_cfg),
        "train": asdict(cfg),
        "device": pick_device(cfg.device).type,
        "torch": torch.__version__,
        "seconds": round(time.time() - t0, 1),
        "fit_seconds": round(_fit_seconds(reports), 1),
        "rows": data.summary(),
        "export": exported,
        "fits": reports,
        "labels": {k: v for k, v in MODEL_LABELS.items() if k in preds},
    }
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_dir / "predictions_torch.npz",
            **{f"p__{k}": v.astype(np.float32) for k, v in preds.items()},
            **{f"c__{k}": v.astype(np.float32) for k, v in conditional.items()},
        )
        write_json(out_dir / "training.json", summary)
    return {**summary, "predictions": preds, "conditional": conditional}


def _fit_seconds(reports: dict[str, Any]) -> float:
    """Training time summed over every fit, including fits read back from an earlier attempt."""
    total = 0.0
    for rep in reports.values():
        for one in [rep] if "refit" in rep else rep.values():
            total += one["tune"]["seconds"] + one["refit"]["seconds"]
    return total


def seed_study(
    data: FunnelData,
    seeds: tuple[int, ...],
    net_cfg: NetConfig | None = None,
    cfg: TrainConfig | None = None,
    out_dir: Path | None = None,
    models: tuple[str, ...] = ("multitask", "no_cross", "shared_bottom"),
    resume: bool = True,
) -> dict[str, Any]:
    """Repeat the chained variants with other seeds (initial weights and batch order) and record
    their test log loss and AUC per stage, to show how much of a difference between two variants is
    run-to-run variation. Same protocol as `train_all`; nothing is exported and no setting changes.

    Writes `seeds.json` under `out_dir`: {"seeds": [...], "models": {name: {stage: {"log_loss": [...],
    "auc": [...]}}}}, one value per seed.
    """
    import json

    from reco.rank import multitask_metrics as mm

    net_cfg = net_cfg or NetConfig()
    cfg = cfg or TrainConfig()
    torch.set_num_threads(max(1, cfg.threads))
    spec, t = data.spec, data.n_tasks
    te = data.rows(TEST)
    variants = {
        "multitask": net_cfg,
        "no_cross": replace(net_cfg, cross_layers=0),
        "shared_bottom": replace(net_cfg, n_experts=1),
    }
    parts = Path(out_dir) / "parts" if out_dir is not None else None
    out: dict[str, Any] = {"seeds": [int(s) for s in seeds], "models": {}}
    for name in models:
        per_stage = {task: {"log_loss": [], "auc": []} for task in spec.tasks}
        for seed in seeds:
            seeded = replace(cfg, seed=int(seed))
            tag = _fingerprint(data, variants[name], seeded)
            cache = parts / f"seed{seed}_{name}.json" if parts is not None else None
            scores = None
            if cache is not None and resume and cache.is_file():
                saved = json.loads(cache.read_text(encoding="utf-8"))
                scores = saved["scores"] if saved.get("fingerprint") == tag else None
            if scores is None:
                _, pred, _ = tune_then_refit(
                    lambda v=variants[name]: build(spec, v),
                    data,
                    list(range(t)),
                    seeded,
                    f"{name} seed {seed}",
                )
                scores = {
                    task: {
                        "log_loss": mm.log_loss(data.y[te, k], pred[te, k]),
                        "auc": mm.auc(data.y[te, k], pred[te, k]),
                    }
                    for k, task in enumerate(spec.tasks)
                }
                if cache is not None:
                    write_json(cache, {"fingerprint": tag, "scores": scores})
            for task in spec.tasks:
                per_stage[task]["log_loss"].append(float(scores[task]["log_loss"]))
                per_stage[task]["auc"].append(float(scores[task]["auc"]))
        out["models"][name] = per_stage
    if out_dir is not None:
        write_json(Path(out_dir) / "seeds.json", out)
    return out
