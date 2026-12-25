"""Mult-VAE (Liang et al., WWW 2018): a variational autoencoder over the user's item vector with a
multinomial likelihood.

    x      binary history, L2-normalised, with input dropout while training
    q(z|x) Gaussian with mean and log-variance from the encoder
    p(x|z) softmax over the catalog from the decoder
    loss   -sum_i x_i log softmax(logits)_i + beta * KL(q(z|x) || N(0, I)),  beta annealed from 0

What is exported takes the binary history and returns the decoder logits at the posterior mean, so
serving is deterministic given the history (the exploration layer adds the randomness).
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from reco.data.store import TRAIN, Dataset
from reco.models.base import HistoryBatch
from reco.models.onnx_models import AutoencoderModel
from reco.train.common import (
    EpochLoop,
    FitReport,
    batches,
    log,
    pick_device,
    seed_everything,
    validation_hook,
)
from reco.train.export import assert_parity, export_onnx

MULTVAE_DEFAULTS: dict[str, Any] = {
    "hidden": 600,
    "latent": 200,
    "dropout": 0.5,
    "beta_cap": 0.2,
    "anneal_steps": 20000,
    "lr": 1e-3,
    "weight_decay": 0.0,
    "batch_size": 512,
    "min_items": 2,
    "epochs": 30,
}


class MultVAE(nn.Module):
    def __init__(self, n_items: int, hidden: int = 600, latent: int = 200, dropout: float = 0.5) -> None:
        super().__init__()
        self.enc1 = nn.Linear(n_items, hidden)
        self.enc2 = nn.Linear(hidden, 2 * latent)
        self.dec1 = nn.Linear(latent, hidden)
        self.dec2 = nn.Linear(hidden, n_items)
        self.drop = nn.Dropout(dropout)
        self.latent = latent
        for layer in (self.enc1, self.enc2, self.dec1, self.dec2):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.normal_(layer.bias, std=0.001)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.drop(F.normalize(x, p=2.0, dim=1, eps=1e-12))
        h = torch.tanh(self.enc1(x))
        out = self.enc2(h)
        return out[:, : self.latent], out[:, self.latent :]

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec2(torch.tanh(self.dec1(z)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Deterministic path used for serving and export: decode the posterior mean."""
        mu, _ = self.encode(x)
        return self.decode(mu)


def vae_loss(logits: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, beta: float):
    nll = -(F.log_softmax(logits, dim=1) * x).sum(dim=1).mean()
    kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)).mean()
    return nll + beta * kl, nll, kl


def fit_multvae(
    ds: Dataset,
    upto: int = TRAIN,
    params: dict[str, Any] | None = None,
    label: str = "multvae",
    validate: bool = True,
    device: str | None = None,
    seed: int = 0,
    eval_every: int = 1,
    patience: int = 3,
    val_users: int = 5000,
    max_seconds: float | None = None,
) -> tuple[AutoencoderModel, FitReport]:
    p = {**MULTVAE_DEFAULTS, **(params or {})}
    seed_everything(seed)
    dev = pick_device(device)
    mat = ds.matrix(upto).tocsr()
    users = np.flatnonzero(np.diff(mat.indptr) >= int(p["min_items"]))
    log(f"{label}: {len(users):,} users, {ds.n_items:,} items, device {dev}")

    model = MultVAE(ds.n_items, int(p["hidden"]), int(p["latent"]), float(p["dropout"])).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=float(p["lr"]), weight_decay=float(p["weight_decay"]))
    rng = np.random.default_rng(seed)
    step = 0

    def dense_rows(rows: np.ndarray) -> torch.Tensor:
        sub = mat[rows]
        x = torch.zeros(len(rows), ds.n_items, device=dev)
        row_idx = np.repeat(np.arange(len(rows)), np.diff(sub.indptr))
        x[torch.from_numpy(row_idx).to(dev), torch.from_numpy(sub.indices.astype(np.int64)).to(dev)] = 1.0
        return x

    def train_one_epoch(_: int) -> float:
        nonlocal step
        total, count = 0.0, 0
        for idx in batches(len(users), int(p["batch_size"]), rng):
            x = dense_rows(users[idx])
            mu, logvar = model.encode(x)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
            beta = float(p["beta_cap"]) * min(1.0, step / max(1, int(p["anneal_steps"])))
            loss, _, _ = vae_loss(model.decode(z), x, mu, logvar, beta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            total += float(loss.detach()) * len(idx)
            count += len(idx)
        return total / max(count, 1)

    def torch_scores(batch: HistoryBatch) -> np.ndarray:
        x = torch.from_numpy(np.asarray(batch.csr(ds.n_items).todense(), dtype=np.float32)).to(dev)
        x = (x > 0).float()
        with torch.no_grad():
            return model(x).cpu().numpy().astype(np.float32)

    hook = validation_hook(torch_scores, ds, upto, validate, val_users, seed)
    report = EpochLoop(model, int(p["epochs"]), hook, eval_every, patience, label, max_seconds).run(
        train_one_epoch
    )
    report.device = str(dev)

    hist = ds.histories(upto)
    check = HistoryBatch.from_histories(hist, np.flatnonzero(hist.lengths() > 0)[:32], max_len=200)
    reference = torch_scores(check)
    with tempfile.TemporaryDirectory() as tmp:
        path = export_onnx(model, torch.zeros(2, ds.n_items), Path(tmp) / "model.onnx", "x", "scores")
        out = AutoencoderModel(label=label, **p).attach(path, ds.n_items)
    model.to(dev)
    report.parity_max_abs_diff = assert_parity(reference, out.score(check), f"{label} ONNX export")
    out.meta.update(training=report.to_json())
    return out, report
