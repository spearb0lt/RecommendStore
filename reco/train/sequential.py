"""SASRec, GRU4Rec and HSTU.

All read a right-aligned sequence of item ids (0 = padding, item i stored as i + 1) and produce one
vector per position; the vector at the last position is the user vector, and scores are dot products
with the (shared) item embedding table. That is exactly what `SequenceEncoderModel` serves.

HSTU here is the encoder layer of Zhai et al. (ICML 2024, arXiv 2402.17152, equations 1 to 3) inside
this project's sequence harness: the same input embeddings, losses, batches and output as SASRec, so
the two differ in the layer only. `_HSTUBlock` says what is taken from the paper, what from the
authors' code and what is left out.

Losses (per position that has a target):

  full_ce          cross-entropy over the whole catalog (Klenitskiy & Vasilev, RecSys 2023)
  sampled_softmax  cross-entropy over the target and `n_neg` uniform negatives shared by the batch
  gbce             generalised binary cross-entropy with `n_neg` uniform negatives per position
                   (Petrov & Macdonald, RecSys 2023, eq. 8 and 27):
                       L = -( beta * log sigmoid(s+) + sum_neg log(1 - sigmoid(s-)) ) / (k + 1)
                       beta = alpha * (t * (1 - 1/alpha) + 1/alpha),  alpha = k / (n_items - 1)
                   t = 0 gives beta = 1, plain BCE; t = 1 is the fully calibrated version.
  bce              the original SASRec loss (Kang & McAuley, ICDM 2018): gbce with k = 1 and t = 0
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from reco.data.store import TRAIN, Dataset
from reco.models.base import HistoryBatch
from reco.models.onnx_models import SequenceEncoderModel
from reco.train.common import (
    EpochLoop,
    FitReport,
    log,
    padded_sequences,
    pick_device,
    seed_everything,
    validation_hook,
)
from reco.train.export import assert_parity, export_onnx

LOSSES = ("full_ce", "sampled_softmax", "gbce", "bce")

SASREC_DEFAULTS: dict[str, Any] = {
    "d": 96,
    "n_layers": 2,
    "n_heads": 2,
    "ff_mult": 2,
    "dropout": 0.2,
    "max_len": 50,
    "loss": "full_ce",
    "n_neg": 256,
    "gbce_t": 0.75,
    "lr": 1e-3,
    "weight_decay": 0.0,
    "batch_size": 512,
    "max_targets": 4096,
    "epochs": 30,
}

GRU4REC_DEFAULTS: dict[str, Any] = {
    "d": 96,
    "hidden": 192,
    "n_layers": 1,
    "dropout": 0.2,
    "max_len": 50,
    "loss": "full_ce",
    "n_neg": 256,
    "gbce_t": 0.75,
    "lr": 1e-3,
    "weight_decay": 0.0,
    "batch_size": 512,
    "max_targets": 4096,
    "epochs": 30,
}


HSTU_DEFAULTS: dict[str, Any] = {
    "d": 96,
    "n_layers": 2,
    "n_heads": 2,
    "dropout": 0.2,
    "max_len": 50,
    "loss": "full_ce",
    "n_neg": 256,
    "gbce_t": 0.75,
    "lr": 1e-3,
    "weight_decay": 0.0,
    "batch_size": 512,
    "max_targets": 4096,
    "epochs": 30,
}

DEFAULTS = {"sasrec": SASREC_DEFAULTS, "gru4rec": GRU4REC_DEFAULTS, "hstu": HSTU_DEFAULTS}


# --------------------------------------------------------------------------------------
# modules
# --------------------------------------------------------------------------------------


class _Block(nn.Module):
    """Pre-norm Transformer block with an explicit attention mask (exports to plain ONNX ops)."""

    def __init__(self, d: int, heads: int, dropout: float, ff_mult: int) -> None:
        super().__init__()
        assert d % heads == 0, "d must be divisible by n_heads"
        self.heads = heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, ff_mult * d)
        self.ff2 = nn.Linear(ff_mult * d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, allow: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        dh = d // self.heads
        qkv = self.qkv(self.ln1(x)).reshape(b, t, 3, self.heads, dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, H, T, dh]
        att = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(dh)
        att = att.masked_fill(~allow.unsqueeze(1), -1e9 if att.dtype == torch.float32 else -1e4)
        att = self.drop(torch.softmax(att, dim=-1))
        y = torch.matmul(att, v).transpose(1, 2).reshape(b, t, d)
        x = x + self.drop(self.out(y))
        return x + self.drop(self.ff2(F.gelu(self.ff1(self.ln2(x)))))


class SASRecEncoder(nn.Module):
    def __init__(
        self,
        n_items: int,
        d: int = 96,
        n_layers: int = 2,
        n_heads: int = 2,
        max_len: int = 50,
        dropout: float = 0.2,
        ff_mult: int = 2,
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.scale = math.sqrt(d)
        self.item_emb = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(_Block(d, n_heads, dropout, ff_mult) for _ in range(n_layers))
        self.ln = nn.LayerNorm(d)
        # masks as constants: ONNX Runtime has no boolean EyeLike
        self.register_buffer(
            "causal", torch.ones(max_len, max_len, dtype=torch.bool).tril(), persistent=False
        )
        self.register_buffer("diagonal", torch.eye(max_len, dtype=torch.bool), persistent=False)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()

    def hidden(self, seq: torch.Tensor) -> torch.Tensor:
        """[B, T] ids -> [B, T, d]. T may be shorter than max_len (leading padding trimmed); the
        sequence is right-aligned, so position embeddings are taken from the end of the table."""
        t = seq.shape[1]
        real = seq.ne(0)
        x = self.item_emb(seq) * self.scale + self.pos_emb.weight[self.max_len - t :]
        x = self.drop(x) * real.unsqueeze(-1)
        # a position may attend to real items at or before it; the diagonal keeps padded rows finite
        allow = (self.causal[:t, :t].unsqueeze(0) & real.unsqueeze(1)) | self.diagonal[:t, :t].unsqueeze(0)
        for block in self.blocks:
            x = block(x, allow) * real.unsqueeze(-1)
        return self.ln(x)


class _HSTUBlock(nn.Module):
    """One HSTU layer (Zhai et al., ICML 2024, section 3; checked on arXiv v3 on 2026-12-26).

        U, V, Q, K = Split(silu(f1(X)))                      (1) pointwise projection
        A V        = silu(Q K^T + rab) V                     (2) spatial aggregation
        Y          = f2(Norm(A V) * U)                       (3) pointwise transformation

    f1 and f2 are one linear layer each, Norm is layer norm, and layers are joined by residual
    connections. There is no softmax: the attention weight of an earlier item is silu of its score,
    whatever the other items score ("pointwise aggregated attention"), and there is no feed-forward
    sub-layer: the gate U takes its place.

    From the authors' code, not the paper (generative-recommenders, `modules/stu.py` and
    `ops/pytorch/pt_hstu_attention.py`, read on 2026-12-26; no code was copied): a layer norm on the
    layer's input, the score scaled by 1 / sqrt(d_qk), the weights divided by the padded sequence
    length, masked positions set to zero after silu, d_qk = d_v = d / heads.

    Departures: `rab` is one learned bias per distance between two positions, shared by the heads,
    with no bucketing (histories here are at most 50 items) and no time term (a history in this
    project is a list of items; the paper drops the bias where there are no timestamps). f2 reads
    Norm(A V) * U as in equation 3; the authors' code appears to concatenate U and X to it, which
    was not verified and is not done here. Stochastic length is for sequences of thousands of
    items and is not implemented.
    """

    def __init__(self, d: int, heads: int, dropout: float, max_len: int) -> None:
        super().__init__()
        assert d % heads == 0, "d must be divisible by n_heads"
        self.heads = heads
        self.max_len = max_len
        self.ln_in = nn.LayerNorm(d, eps=1e-6)
        self.uvqk = nn.Linear(d, 4 * d)  # f1
        self.ln_av = nn.LayerNorm(d, eps=1e-6)
        self.out = nn.Linear(d, d)  # f2
        self.rab = nn.Parameter(torch.zeros(max_len))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, allow: torch.Tensor, distance: torch.Tensor) -> torch.Tensor:
        """x [B, T, d]; allow [B, T, T] bool, true where row i may read column j; distance [T, T]
        holds i - j (0 above the diagonal, where `allow` is false)."""
        b, t, d = x.shape
        dh = d // self.heads
        u, v, q, k = F.silu(self.uvqk(self.ln_in(x))).chunk(4, dim=-1)
        q = q.reshape(b, t, self.heads, dh).transpose(1, 2)  # [B, H, T, dh]
        k = k.reshape(b, t, self.heads, dh).transpose(1, 2)
        v = v.reshape(b, t, self.heads, dh).transpose(1, 2)
        score = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(dh) + self.rab[distance]
        att = F.silu(score) * allow.unsqueeze(1).to(score.dtype) / self.max_len
        av = torch.matmul(att, v).transpose(1, 2).reshape(b, t, d)
        return x + self.drop(self.out(self.ln_av(av) * u))


class HSTUEncoder(nn.Module):
    """SASRecEncoder with HSTU layers: the same item and position embeddings in, the same layer
    norm out, so a difference between the two models is a difference between the layers."""

    def __init__(
        self,
        n_items: int,
        d: int = 96,
        n_layers: int = 2,
        n_heads: int = 2,
        max_len: int = 50,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.scale = math.sqrt(d)
        self.item_emb = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(_HSTUBlock(d, n_heads, dropout, max_len) for _ in range(n_layers))
        self.ln = nn.LayerNorm(d)
        steps = torch.arange(max_len)
        self.register_buffer(
            "causal", torch.ones(max_len, max_len, dtype=torch.bool).tril(), persistent=False
        )
        self.register_buffer(
            "distance", (steps.unsqueeze(1) - steps.unsqueeze(0)).clamp(min=0), persistent=False
        )
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()

    def hidden(self, seq: torch.Tensor) -> torch.Tensor:
        """[B, T] ids -> [B, T, d], T at most max_len, right-aligned like SASRecEncoder.hidden."""
        t = seq.shape[1]
        real = seq.ne(0)
        x = self.item_emb(seq) * self.scale + self.pos_emb.weight[self.max_len - t :]
        x = self.drop(x) * real.unsqueeze(-1)
        # a position reads real items at or before it; a padded row reads nothing and stays zero
        allow = self.causal[:t, :t].unsqueeze(0) & real.unsqueeze(1)
        distance = self.distance[:t, :t]
        for block in self.blocks:
            x = block(x, allow, distance) * real.unsqueeze(-1)
        return self.ln(x)


class GRUEncoder(nn.Module):
    def __init__(
        self,
        n_items: int,
        d: int = 96,
        hidden: int = 192,
        n_layers: int = 1,
        max_len: int = 50,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.item_emb = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.gru = nn.GRU(d, hidden, num_layers=n_layers, batch_first=True)
        self.proj = nn.Linear(hidden, d)
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()

    def hidden(self, seq: torch.Tensor) -> torch.Tensor:
        """The GRU must not run over padding, and the padding is on the left. So the sequence is
        shifted to the left edge, the GRU runs over it, and the outputs are shifted back. Outputs at
        positions after the last real item are never read."""
        t = seq.shape[1]
        shift = (t - seq.ne(0).sum(dim=1)).unsqueeze(1)  # number of padded positions per row
        steps = torch.arange(t, device=seq.device).unsqueeze(0)
        left = seq.gather(1, (steps + shift).clamp(max=t - 1))
        out, _ = self.gru(self.drop(self.item_emb(left)))
        out = self.proj(self.drop(out))
        back = (steps - shift).clamp(min=0)
        return out.gather(1, back.unsqueeze(-1).expand(-1, -1, out.shape[-1]))


class _LastPosition(nn.Module):
    """What is exported: ids [B, max_len] -> user vector [B, d]."""

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        return self.encoder.hidden(seq)[:, -1]


def build_encoder(arch: str, n_items: int, p: dict[str, Any]) -> nn.Module:
    if arch == "sasrec":
        return SASRecEncoder(
            n_items, p["d"], p["n_layers"], p["n_heads"], p["max_len"], p["dropout"], p["ff_mult"]
        )
    if arch == "gru4rec":
        return GRUEncoder(n_items, p["d"], p["hidden"], p["n_layers"], p["max_len"], p["dropout"])
    if arch == "hstu":
        return HSTUEncoder(n_items, p["d"], p["n_layers"], p["n_heads"], p["max_len"], p["dropout"])
    raise ValueError(f"unknown sequence architecture: {arch}")


# --------------------------------------------------------------------------------------
# losses
# --------------------------------------------------------------------------------------


def gbce_beta(k: int, n_items: int, t: float) -> float:
    alpha = k / (n_items - 1)
    return alpha * (t * (1.0 - 1.0 / alpha) + 1.0 / alpha)


def sequence_loss(
    hid: torch.Tensor,
    targets: torch.Tensor,
    table: torch.Tensor,
    loss: str,
    n_neg: int = 256,
    gbce_t: float = 0.75,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """hid [N, d] at the positions that have a target; targets [N] in 1..n_items; table [n_items+1, d]."""
    n_items = table.shape[0] - 1
    if loss == "full_ce":
        return F.cross_entropy(hid @ table[1:].T, targets - 1)
    if loss == "sampled_softmax":
        neg = torch.randint(1, n_items + 1, (n_neg,), device=hid.device, generator=generator)
        pos_logit = (hid * table[targets]).sum(-1, keepdim=True)
        neg_logit = hid @ table[neg].T
        # a sampled negative that is this row's target is not a negative
        neg_logit = neg_logit.masked_fill(neg.unsqueeze(0) == targets.unsqueeze(1), -1e4)
        logits = torch.cat([pos_logit, neg_logit], dim=1)
        return F.cross_entropy(logits, torch.zeros(len(hid), dtype=torch.long, device=hid.device))
    if loss in ("gbce", "bce"):
        k = 1 if loss == "bce" else n_neg
        beta = 1.0 if loss == "bce" else gbce_beta(k, n_items, gbce_t)
        neg = torch.randint(1, n_items + 1, (len(hid), k), device=hid.device, generator=generator)
        pos = (hid * table[targets]).sum(-1)
        negs = torch.einsum("nd,nkd->nk", hid, table[neg])
        keep = (neg != targets.unsqueeze(1)).to(negs.dtype)
        per_row = -(beta * F.logsigmoid(pos) + (F.logsigmoid(-negs) * keep).sum(dim=1)) / (k + 1)
        return per_row.mean()
    raise ValueError(f"unknown loss {loss!r}; choose from {LOSSES}")


# --------------------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------------------


def _length_bucketed_batches(
    lengths: np.ndarray, batch_size: int, max_targets: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """Batches of rows with similar length (so leading padding can be trimmed), in random order.

    A batch holds at most `batch_size` rows and at most `max_targets` prediction targets. The second
    limit is what bounds memory: the full-softmax logits are [targets, n_items], and a batch of long
    histories has fifty targets per row.
    """
    noisy = lengths + rng.uniform(0.0, 2.0, size=len(lengths))
    order = np.argsort(noisy, kind="stable")
    targets = np.maximum(lengths[order] - 1, 1)
    chunks: list[np.ndarray] = []
    start, budget = 0, 0
    for i, t in enumerate(targets):
        if i > start and (i - start >= batch_size or budget + t > max_targets):
            chunks.append(order[start:i])
            start, budget = i, 0
        budget += int(t)
    if start < len(order):
        chunks.append(order[start:])
    return [chunks[i] for i in rng.permutation(len(chunks))]


def torch_scores(encoder: nn.Module, batch: HistoryBatch, max_len: int, device: torch.device) -> np.ndarray:
    """Scores from the PyTorch model for a batch of histories; zeros for an empty history."""
    seq = torch.from_numpy(batch.padded(max_len)).to(device)
    with torch.no_grad():
        user = encoder.hidden(seq)[:, -1].float()
        scores = user @ encoder.item_emb.weight[1:].float().T
    out = scores.cpu().numpy().astype(np.float32)
    empty = np.fromiter((len(x) == 0 for x in batch.items), dtype=bool, count=len(batch))
    out[empty] = 0.0
    return out


def to_serving(
    encoder: nn.Module, arch: str, label: str, params: dict[str, Any], check_batch: HistoryBatch | None = None
) -> tuple[SequenceEncoderModel, float | None]:
    """Export the encoder and wrap it in the serving class. Returns (model, parity difference)."""
    max_len = int(params["max_len"])
    device = next(encoder.parameters()).device
    reference = None
    if check_batch is not None:
        reference = torch_scores(encoder, check_batch, max_len, device)
    cpu = encoder.cpu().eval()
    item_emb = cpu.item_emb.weight[1:].detach().numpy().astype(np.float32).copy()
    with tempfile.TemporaryDirectory() as tmp:
        onnx_path = export_onnx(
            _LastPosition(cpu),
            torch.zeros(2, max_len, dtype=torch.long),
            Path(tmp) / "encoder.onnx",
            "seq",
            "user",
        )
        model = SequenceEncoderModel(label=label, family="sequential", arch=arch, **params)
        model.attach(onnx_path, item_emb)
    diff = None
    if reference is not None and check_batch is not None:
        diff = assert_parity(reference, model.score(check_batch), f"{label} ONNX export")
    encoder.to(device)
    return model, diff


def fit_sequential(
    arch: str,
    ds: Dataset,
    upto: int = TRAIN,
    params: dict[str, Any] | None = None,
    label: str | None = None,
    validate: bool = True,
    device: str | None = None,
    seed: int = 0,
    eval_every: int = 1,
    patience: int = 3,
    val_users: int = 5000,
    max_seconds: float | None = None,
) -> tuple[SequenceEncoderModel, FitReport]:
    """Train SASRec, GRU4Rec or HSTU on interactions with split <= upto and return the serving model.

    validate=True (only with upto=TRAIN) stops on the validation period and keeps the best epoch.
    validate=False runs exactly params["epochs"] epochs: pass the epoch count found on validation.
    """
    assert arch in DEFAULTS, f"unknown sequence architecture: {arch}"
    p = {**DEFAULTS[arch], **(params or {})}
    label = label or arch
    assert p["loss"] in LOSSES, f"loss must be one of {LOSSES}"
    seed_everything(seed)
    dev = pick_device(device)
    max_len = int(p["max_len"])

    hist = ds.histories(upto)
    seqs, _ = padded_sequences(hist, max_len + 1, min_len=2)
    lengths = (seqs != 0).sum(axis=1)
    data = torch.from_numpy(seqs.astype(np.int32)).to(dev)
    log(
        f"{label}: {len(seqs):,} training sequences, {int(lengths.sum() - len(seqs)):,} targets, device {dev}"
    )

    encoder = build_encoder(arch, ds.n_items, p).to(dev)
    opt = torch.optim.AdamW(encoder.parameters(), lr=float(p["lr"]), weight_decay=float(p["weight_decay"]))
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)

    def train_one_epoch(_: int) -> float:
        total, count = 0.0, 0
        for rows in _length_bucketed_batches(lengths, int(p["batch_size"]), int(p["max_targets"]), rng):
            batch = data[torch.from_numpy(rows).to(dev)].long()
            first = int(torch.nonzero(batch.ne(0).any(dim=0))[0])  # trim columns that are all padding
            batch = batch[:, first:]
            inp, tgt = batch[:, :-1], batch[:, 1:]
            valid = inp.ne(0) & tgt.ne(0)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                hid = encoder.hidden(inp)[valid]
                loss = sequence_loss(
                    hid,
                    tgt[valid],
                    encoder.item_emb.weight,
                    p["loss"],
                    int(p["n_neg"]),
                    float(p["gbce_t"]),
                    gen,
                )
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(encoder.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                encoder.item_emb.weight[0].zero_()
            total += float(loss.detach()) * int(valid.sum())
            count += int(valid.sum())
        return total / max(count, 1)

    hook = validation_hook(
        lambda b: torch_scores(encoder, b, max_len, dev), ds, upto, validate, val_users, seed
    )
    loop = EpochLoop(encoder, int(p["epochs"]), hook, eval_every, patience, label, max_seconds)
    report = loop.run(train_one_epoch)
    report.device = str(dev)

    check_users = np.flatnonzero(hist.lengths() > 0)[:64]
    check = HistoryBatch.from_histories(hist, check_users, max_len=200)
    model, diff = to_serving(encoder, arch, label, p, check)
    report.parity_max_abs_diff = diff
    model.meta.update(arch=arch, training=report.to_json())
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return model, report
