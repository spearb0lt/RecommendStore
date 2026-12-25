"""BPR and LightGCN, both in a form that scores any history.

The textbook versions of both models learn one embedding per user id, which cannot serve a visitor
who was not in the training data and cannot be evaluated on a history that changes over time. Here
a user is always a pooled function of the items in the history:

  bpr       user = mean of the item embeddings in the history            -> PooledEmbedding
  lightgcn  user = degree-normalised sum of propagated item embeddings   -> GraphPooled

Both are trained with the BPR pairwise loss (Rendle et al., UAI 2009). For each observed item the
user vector is computed from the *other* items of the history (leave-one-out), because at serving
time the item to predict is never part of the history.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from reco.data.store import TRAIN, Dataset
from reco.models.base import HistoryBatch
from reco.models.latent import GraphPooled, PooledEmbedding
from reco.train.common import (
    EpochLoop,
    FitReport,
    log,
    padded_sequences,
    pick_device,
    seed_everything,
    validation_hook,
)
from reco.train.export import assert_parity
from reco.train.sequential import _length_bucketed_batches

BPR_DEFAULTS: dict[str, Any] = {
    "d": 96,
    "n_neg": 8,
    "reg": 1e-5,
    "lr": 2e-3,
    "max_len": 50,
    "batch_size": 4096,
    "max_targets": 32768,
    "epochs": 30,
}

LIGHTGCN_DEFAULTS: dict[str, Any] = {
    "d": 96,
    "n_hops": 1,  # pairs of propagation steps: 1 is the usual three-layer LightGCN
    "n_neg": 8,
    "reg": 1e-5,
    "lr": 2e-3,
    "max_len": 50,
    "batch_size": 4096,
    "max_targets": 32768,
    "epochs": 30,
}


def _bpr_terms(
    user: torch.Tensor, pos_vec: torch.Tensor, neg_vec: torch.Tensor, pos_bias, neg_bias
) -> torch.Tensor:
    """-log sigmoid(score(pos) - score(neg)) for user [N, d], pos_vec [N, d], neg_vec [N, K, d]."""
    pos = (user * pos_vec).sum(-1, keepdim=True)
    neg = torch.einsum("nd,nkd->nk", user, neg_vec)
    if pos_bias is not None:
        pos = pos + pos_bias.unsqueeze(-1)
        neg = neg + neg_bias
    return -F.logsigmoid(pos - neg)


class _PooledBPR(nn.Module):
    def __init__(self, n_items: int, d: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.bias = nn.Embedding(n_items + 1, 1, padding_idx=0)
        nn.init.normal_(self.emb.weight, std=0.05)
        nn.init.zeros_(self.bias.weight)
        with torch.no_grad():
            self.emb.weight[0].zero_()


def _leave_one_out(vecs: torch.Tensor, real: torch.Tensor, power: float) -> torch.Tensor:
    """For every position, the pooled vector of the other real positions: (sum - self) / (n-1)^power."""
    vecs = vecs * real.unsqueeze(-1)
    total = vecs.sum(dim=1, keepdim=True)
    n = real.sum(dim=1).clamp(min=2).to(vecs.dtype)
    return (total - vecs) / (n - 1).pow(power).view(-1, 1, 1)


def _sample_negatives(shape: tuple[int, ...], n_items: int, device, generator) -> torch.Tensor:
    return torch.randint(1, n_items + 1, shape, device=device, generator=generator)


def fit_bpr(
    ds: Dataset,
    upto: int = TRAIN,
    params: dict[str, Any] | None = None,
    label: str = "bpr",
    validate: bool = True,
    device: str | None = None,
    seed: int = 0,
    eval_every: int = 1,
    patience: int = 3,
    val_users: int = 5000,
    max_seconds: float | None = None,
) -> tuple[PooledEmbedding, FitReport]:
    p = {**BPR_DEFAULTS, **(params or {})}
    seed_everything(seed)
    dev = pick_device(device)
    hist = ds.histories(upto)
    seqs, _ = padded_sequences(hist, int(p["max_len"]), min_len=2)
    lengths = (seqs != 0).sum(axis=1)
    data = torch.from_numpy(seqs.astype(np.int32)).to(dev)
    log(f"{label}: {len(seqs):,} users, {int(lengths.sum()):,} positives, device {dev}")

    model = _PooledBPR(ds.n_items, int(p["d"])).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=float(p["lr"]))
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    k = int(p["n_neg"])

    def train_one_epoch(_: int) -> float:
        total, count = 0.0, 0
        for rows in _length_bucketed_batches(lengths + 1, int(p["batch_size"]), int(p["max_targets"]), rng):
            seq = data[torch.from_numpy(rows).to(dev)].long()
            seq = seq[:, int(torch.nonzero(seq.ne(0).any(dim=0))[0]) :]
            real = seq.ne(0)
            vecs = model.emb(seq)
            user = _leave_one_out(vecs, real, power=1.0)[real]
            pos_items = seq[real]
            neg_items = _sample_negatives((len(pos_items), k), ds.n_items, dev, gen)
            neg_vec = model.emb(neg_items)
            terms = _bpr_terms(
                user,
                vecs[real],
                neg_vec,
                model.bias(pos_items).squeeze(-1),
                model.bias(neg_items).squeeze(-1),
            )
            keep = (neg_items != pos_items.unsqueeze(1)).to(terms.dtype)
            loss = (terms * keep).sum() / keep.sum().clamp(min=1)
            l2 = vecs[real].pow(2).sum(-1).mean() + neg_vec.pow(2).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            (loss + float(p["reg"]) * l2).backward()
            opt.step()
            with torch.no_grad():
                model.emb.weight[0].zero_()
                model.bias.weight[0].zero_()
            total += float(loss.detach()) * len(pos_items)
            count += len(pos_items)
        return total / max(count, 1)

    def serving() -> PooledEmbedding:
        out = PooledEmbedding(label=label, l2_normalize=False, recency_decay=1.0, family="latent", **p)
        return out.set_embeddings(
            model.emb.weight[1:].detach().cpu().numpy(), model.bias.weight[1:, 0].detach().cpu().numpy()
        )

    hook = validation_hook(lambda b: serving().score(b), ds, upto, validate, val_users, seed)
    report = EpochLoop(model, int(p["epochs"]), hook, eval_every, patience, label, max_seconds).run(
        train_one_epoch
    )
    report.device = str(dev)
    out = serving()
    out.meta.update(training=report.to_json())
    report.parity_max_abs_diff = 0.0  # the serving model is the arrays themselves; nothing is exported
    return out, report


# --------------------------------------------------------------------------------------
# LightGCN
# --------------------------------------------------------------------------------------


def normalised_graph(ds: Dataset, upto: int, device) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """A_hat [users, items] with entries 1 / sqrt(deg_u * deg_i), its transpose, and the item degrees."""
    mat = ds.matrix(upto).tocoo()
    deg_u = np.bincount(mat.row, minlength=ds.n_users).astype(np.float64)
    deg_i = np.bincount(mat.col, minlength=ds.n_items).astype(np.float64)
    val = (1.0 / np.sqrt(deg_u[mat.row] * deg_i[mat.col])).astype(np.float32)
    idx = torch.from_numpy(np.vstack([mat.row, mat.col]).astype(np.int64))
    a = torch.sparse_coo_tensor(idx, torch.from_numpy(val), (ds.n_users, ds.n_items)).coalesce().to(device)
    return a, a.transpose(0, 1).coalesce(), deg_i


class _ItemGCN(nn.Module):
    def __init__(self, n_items: int, d: int, n_hops: int) -> None:
        super().__init__()
        self.e0 = nn.Parameter(torch.empty(n_items, d))
        self.n_hops = n_hops
        nn.init.normal_(self.e0, std=0.05)

    def propagate(self, a: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
        """G = mean of (A_hat^T A_hat)^m E0 for m = 0..n_hops."""
        layer, total = self.e0, self.e0
        for _ in range(self.n_hops):
            layer = torch.sparse.mm(at, torch.sparse.mm(a, layer))
            total = total + layer
        return total / (self.n_hops + 1)


def fit_lightgcn(
    ds: Dataset,
    upto: int = TRAIN,
    params: dict[str, Any] | None = None,
    label: str = "lightgcn",
    validate: bool = True,
    device: str | None = None,
    seed: int = 0,
    eval_every: int = 1,
    patience: int = 3,
    val_users: int = 5000,
    max_seconds: float | None = None,
) -> tuple[GraphPooled, FitReport]:
    p = {**LIGHTGCN_DEFAULTS, **(params or {})}
    seed_everything(seed)
    dev = pick_device(device)
    hist = ds.histories(upto)
    seqs, _ = padded_sequences(hist, int(p["max_len"]), min_len=2)
    lengths = (seqs != 0).sum(axis=1)
    data = torch.from_numpy(seqs.astype(np.int32)).to(dev)
    a, at, deg_i = normalised_graph(ds, upto, dev)
    weight_np = (1.0 / np.sqrt(np.maximum(deg_i, 1.0))).astype(np.float32)
    # index 0 is padding
    weight = torch.from_numpy(np.concatenate([[0.0], weight_np]).astype(np.float32)).to(dev)
    log(f"{label}: {len(seqs):,} users, {a._nnz():,} edges, device {dev}")

    model = _ItemGCN(ds.n_items, int(p["d"]), int(p["n_hops"])).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=float(p["lr"]))
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    k = int(p["n_neg"])
    pad_row = torch.zeros(1, int(p["d"]), device=dev)

    def train_one_epoch(_: int) -> float:
        total, count = 0.0, 0
        for rows in _length_bucketed_batches(lengths + 1, int(p["batch_size"]), int(p["max_targets"]), rng):
            seq = data[torch.from_numpy(rows).to(dev)].long()
            seq = seq[:, int(torch.nonzero(seq.ne(0).any(dim=0))[0]) :]
            real = seq.ne(0)
            table = torch.cat([pad_row, model.propagate(a, at)], dim=0)  # [n_items + 1, d]
            vecs = table[seq]
            user = _leave_one_out(vecs * weight[seq].unsqueeze(-1), real, power=0.5)[real]
            pos_items = seq[real]
            neg_items = _sample_negatives((len(pos_items), k), ds.n_items, dev, gen)
            terms = _bpr_terms(user, vecs[real], table[neg_items], None, None)
            keep = (neg_items != pos_items.unsqueeze(1)).to(terms.dtype)
            loss = (terms * keep).sum() / keep.sum().clamp(min=1)
            # as in the paper, the penalty is on the layer-0 embeddings of the items in the batch
            ego = (
                model.e0[pos_items - 1].pow(2).sum(-1).mean() + model.e0[neg_items - 1].pow(2).sum(-1).mean()
            )
            opt.zero_grad(set_to_none=True)
            (loss + float(p["reg"]) * ego).backward()
            opt.step()
            total += float(loss.detach()) * len(pos_items)
            count += len(pos_items)
        return total / max(count, 1)

    def serving() -> GraphPooled:
        with torch.no_grad():
            g = model.propagate(a, at).cpu().numpy()
        return GraphPooled(label=label, **p).set_embeddings(g, weight_np)

    def torch_scores(batch: HistoryBatch) -> np.ndarray:
        """The same scores computed the training way, for the parity check."""
        with torch.no_grad():
            g = model.propagate(a, at)
            out = np.zeros((len(batch), ds.n_items), dtype=np.float32)
            for row, items in enumerate(batch.items):
                uniq = np.unique(items)
                if len(uniq) == 0:
                    continue
                ids = torch.from_numpy(uniq.astype(np.int64)).to(dev)
                user = (g[ids] * weight[ids + 1].unsqueeze(-1)).sum(0) / float(np.sqrt(len(uniq)))
                out[row] = (g @ user).cpu().numpy()
        return out

    hook = validation_hook(lambda b: serving().score(b), ds, upto, validate, val_users, seed)
    report = EpochLoop(model, int(p["epochs"]), hook, eval_every, patience, label, max_seconds).run(
        train_one_epoch
    )
    report.device = str(dev)
    out = serving()
    check = HistoryBatch.from_histories(hist, np.flatnonzero(hist.lengths() > 0)[:32], max_len=200)
    report.parity_max_abs_diff = assert_parity(torch_scores(check), out.score(check), f"{label} export")
    out.meta.update(training=report.to_json())
    return out, report
