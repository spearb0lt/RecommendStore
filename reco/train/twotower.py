"""Two-tower retrieval with a sampling-bias-corrected in-batch softmax (Yi et al., RecSys 2019).

    user tower   ids of the recent history -> pooled with learned recency weights -> MLP -> unit vector
    item tower   id embedding + department, category, brand, price band (+ text embedding if present)
                 -> MLP -> unit vector

    logit(i, j) = <u_i, v_j> / temperature - log p_j        (eq. "s^c" of the paper)

where p_j is the probability that item j appears in a batch, estimated from its share of the
training interactions. Without the correction popular items are over-penalised, because they show
up as negatives in almost every batch. The correction is used in training only.

Cold start: the id embedding is dropped at random while training and always for items that have no
training interactions, so those items are placed by their content features alone.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from reco import config
from reco.data.store import TRAIN, Dataset
from reco.models.base import HistoryBatch
from reco.models.onnx_models import SequenceEncoderModel
from reco.train.common import (
    EpochLoop,
    FitReport,
    batches,
    item_log_frequency,
    log,
    padded_sequences,
    pick_device,
    seed_everything,
    validation_hook,
)
from reco.train.export import assert_parity, export_onnx

TEXT_EMBEDDINGS = config.ARTIFACTS / "embeddings" / "text.npy"

TWOTOWER_DEFAULTS: dict[str, Any] = {
    "d": 96,
    "id_dim": 64,
    "hidden": 256,
    "max_len": 50,
    "temperature": 0.07,
    "id_dropout": 0.2,
    "logq": True,
    "use_text": True,
    "lr": 1e-3,
    "weight_decay": 1e-6,
    "batch_size": 4096,
    "epochs": 60,
}


# --------------------------------------------------------------------------------------
# item features
# --------------------------------------------------------------------------------------


def _contiguous(values: np.ndarray) -> tuple[np.ndarray, int]:
    _, inverse = np.unique(values, return_inverse=True)
    return inverse.astype(np.int64), int(inverse.max()) + 1


def item_features(ds: Dataset, use_text: bool = True, price_bins: int = 20) -> dict[str, Any]:
    """Static catalog features per item. Nothing here is computed from interactions, so the same
    features are valid for every split; ratings are left out because the dataset's rating
    aggregates cover the whole time range, including the test period."""
    frame = ds.items_frame
    dept = ds.item_dept.astype(np.int64)
    cat, n_cat = _contiguous(ds.item_cat)
    cat_l1, n_l1 = _contiguous(ds.item_cat_l1)
    brands = np.array([(b or "").strip().lower() for b in frame["brand"].to_list()], dtype=object)
    names, counts = np.unique(brands, return_counts=True)
    keep = {name: i + 2 for i, name in enumerate(names[(counts >= 2) & (names != "")])}
    # 0 = brand missing, 1 = a brand that appears once
    brand = np.array([0 if b == "" else keep.get(b, 1) for b in brands], dtype=np.int64)
    price = ds.item_price.astype(np.float64)
    known = np.isfinite(price) & (price > 0)
    band = np.zeros(ds.n_items, dtype=np.int64)  # 0 = price missing
    if known.any():
        edges = np.quantile(np.log(price[known]), np.linspace(0, 1, price_bins + 1)[1:-1])
        band[known] = 1 + np.searchsorted(edges, np.log(price[known]))
    text = None
    if use_text and TEXT_EMBEDDINGS.exists():
        text = np.load(TEXT_EMBEDDINGS).astype(np.float32)
        assert text.shape[0] == ds.n_items, "text embeddings do not match the catalog"
    return {
        "dept": dept,
        "cat": cat,
        "cat_l1": cat_l1,
        "brand": brand,
        "band": band,
        "text": text,
        "sizes": {
            "dept": len(ds.depts),
            "cat": n_cat,
            "cat_l1": n_l1,
            "brand": len(keep) + 2,
            "band": price_bins + 1,
        },
    }


# --------------------------------------------------------------------------------------
# modules
# --------------------------------------------------------------------------------------


class ItemTower(nn.Module):
    def __init__(self, n_items: int, feats: dict[str, Any], d: int, id_dim: int, hidden: int) -> None:
        super().__init__()
        sizes = feats["sizes"]
        self.id_emb = nn.Embedding(n_items, id_dim)
        self.dept = nn.Embedding(sizes["dept"], 8)
        self.cat = nn.Embedding(sizes["cat"], 32)
        self.cat_l1 = nn.Embedding(sizes["cat_l1"], 16)
        self.brand = nn.Embedding(sizes["brand"], 32)
        self.band = nn.Embedding(sizes["band"], 8)
        width = id_dim + 8 + 32 + 16 + 32 + 8
        self.text_proj = None
        if feats["text"] is not None:
            self.text_proj = nn.Linear(feats["text"].shape[1], 64)
            self.register_buffer("text", torch.from_numpy(feats["text"]), persistent=False)
            width += 64
        for name in ("dept", "cat", "cat_l1", "brand", "band"):
            self.register_buffer(f"f_{name}", torch.from_numpy(feats[name]), persistent=False)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, d))
        nn.init.normal_(self.id_emb.weight, std=0.05)

    def forward(self, items: torch.Tensor, id_keep: torch.Tensor) -> torch.Tensor:
        """items [N] (0-based), id_keep [N] in {0, 1}: whether the id embedding is used."""
        parts = [
            self.id_emb(items) * id_keep.unsqueeze(-1),
            self.dept(self.f_dept[items]),
            self.cat(self.f_cat[items]),
            self.cat_l1(self.f_cat_l1[items]),
            self.brand(self.f_brand[items]),
            self.band(self.f_band[items]),
        ]
        if self.text_proj is not None:
            parts.append(self.text_proj(self.text[items]))
        return F.normalize(self.mlp(torch.cat(parts, dim=-1)), dim=-1)


class UserTower(nn.Module):
    """ids [B, max_len] (right-aligned, 0 = padding, item i stored as i + 1) -> unit vector [B, d]."""

    def __init__(
        self,
        n_items: int,
        cat_of_item: np.ndarray,
        n_cat: int,
        d: int,
        id_dim: int,
        hidden: int,
        max_len: int,
    ):
        super().__init__()
        self.id_emb = nn.Embedding(n_items + 1, id_dim, padding_idx=0)
        self.cat_emb = nn.Embedding(n_cat + 1, id_dim, padding_idx=0)
        lookup = np.concatenate([[0], cat_of_item + 1]).astype(np.int64)
        self.register_buffer("cat_of", torch.from_numpy(lookup), persistent=True)
        self.pos_logit = nn.Parameter(torch.zeros(max_len))
        self.mlp = nn.Sequential(nn.Linear(id_dim, hidden), nn.ReLU(), nn.Linear(hidden, d))
        nn.init.normal_(self.id_emb.weight, std=0.05)
        nn.init.normal_(self.cat_emb.weight, std=0.05)
        with torch.no_grad():
            self.id_emb.weight[0].zero_()
            self.cat_emb.weight[0].zero_()

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        real = seq.ne(0)
        x = self.id_emb(seq) + self.cat_emb(self.cat_of[seq])
        logits = self.pos_logit.unsqueeze(0).expand(seq.shape[0], -1).masked_fill(~real, -1e9)
        w = torch.softmax(logits, dim=1) * real  # a row of padding pools to the zero vector
        pooled = (x * w.unsqueeze(-1)).sum(dim=1)
        return F.normalize(self.mlp(pooled), dim=-1)


# --------------------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------------------


def corrected_logits(
    user: torch.Tensor,
    item: torch.Tensor,
    targets: torch.Tensor,
    log_p: torch.Tensor | None,
    temperature: float,
) -> torch.Tensor:
    """In-batch logits [B, B] with the logQ correction; the positive of row i is column i.

    A column that holds the same item as the row's own target is that row's positive again, not a
    negative, so it is masked out.
    """
    logits = user @ item.T / temperature
    if log_p is not None:
        logits = logits - log_p[targets].unsqueeze(0)
    same = targets.unsqueeze(0) == targets.unsqueeze(1)
    same.fill_diagonal_(False)
    return logits.masked_fill(same, -1e9)


def _prefix_and_target(
    batch: torch.Tensor, lengths: torch.Tensor, gen: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """From right-aligned rows [B, L+1], pick one target per row at random (not the first event) and
    return the right-aligned history before it [B, L] and the target ids [B]."""
    width = batch.shape[1]
    max_len = width - 1
    offset = (
        (torch.rand(len(batch), device=batch.device, generator=gen) * (lengths - 1)).long().clamp(max=max_len)
    )
    col = width - lengths + 1 + offset.clamp(max=(lengths - 2).clamp(min=0))  # column of the target
    target = batch.gather(1, col.unsqueeze(1)).squeeze(1)
    src = torch.arange(max_len, device=batch.device).unsqueeze(0) + (col.unsqueeze(1) - max_len)
    prefix = batch.gather(1, src.clamp(min=0)) * (src >= 0)
    return prefix, target


def fit_twotower(
    ds: Dataset,
    upto: int = TRAIN,
    params: dict[str, Any] | None = None,
    label: str = "twotower",
    validate: bool = True,
    device: str | None = None,
    seed: int = 0,
    eval_every: int = 2,
    patience: int = 3,
    val_users: int = 5000,
    max_seconds: float | None = None,
) -> tuple[SequenceEncoderModel, FitReport]:
    p = {**TWOTOWER_DEFAULTS, **(params or {})}
    seed_everything(seed)
    dev = pick_device(device)
    max_len = int(p["max_len"])
    feats = item_features(ds, use_text=bool(p["use_text"]))
    hist = ds.histories(upto)
    seqs, _ = padded_sequences(hist, max_len + 1, min_len=2)
    lengths = torch.from_numpy((seqs != 0).sum(axis=1)).to(dev)
    data = torch.from_numpy(seqs.astype(np.int32)).to(dev)
    has_id = torch.from_numpy((ds.item_counts(upto) > 0).astype(np.float32)).to(dev)
    log_p = torch.from_numpy(item_log_frequency(ds, upto)).to(dev) if p["logq"] else None
    log(
        f"{label}: {len(seqs):,} users, text features {'on' if feats['text'] is not None else 'off'}, "
        f"{int((has_id == 0).sum())} items without interactions, device {dev}"
    )

    items = ItemTower(ds.n_items, feats, int(p["d"]), int(p["id_dim"]), int(p["hidden"])).to(dev)
    users = UserTower(
        ds.n_items,
        feats["cat"],
        feats["sizes"]["cat"],
        int(p["d"]),
        int(p["id_dim"]),
        int(p["hidden"]),
        max_len,
    ).to(dev)
    both = nn.ModuleList([items, users])
    opt = torch.optim.AdamW(both.parameters(), lr=float(p["lr"]), weight_decay=float(p["weight_decay"]))
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)

    def train_one_epoch(_: int) -> float:
        total, count = 0.0, 0
        for idx in batches(len(seqs), int(p["batch_size"]), rng):
            rows = torch.from_numpy(idx).to(dev)
            prefix, target = _prefix_and_target(data[rows].long(), lengths[rows], gen)
            target0 = target - 1
            keep = (torch.rand(len(rows), device=dev, generator=gen) >= float(p["id_dropout"])).float()
            item_vec = items(target0, keep * has_id[target0])
            logits = corrected_logits(users(prefix), item_vec, target0, log_p, float(p["temperature"]))
            loss = F.cross_entropy(logits, torch.arange(len(rows), device=dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                users.id_emb.weight[0].zero_()
                users.cat_emb.weight[0].zero_()
            total += float(loss.detach()) * len(rows)
            count += len(rows)
        return total / max(count, 1)

    def item_matrix() -> torch.Tensor:
        with torch.no_grad():
            every = torch.arange(ds.n_items, device=dev)
            return torch.cat([items(chunk, has_id[chunk]) for chunk in every.split(8192)], dim=0)

    def torch_scores(batch: HistoryBatch) -> np.ndarray:
        seq = torch.from_numpy(batch.padded(max_len)).to(dev)
        with torch.no_grad():
            out = (users(seq) @ item_matrix().T).cpu().numpy().astype(np.float32)
        empty = np.fromiter((len(x) == 0 for x in batch.items), dtype=bool, count=len(batch))
        out[empty] = 0.0
        return out

    hook = validation_hook(torch_scores, ds, upto, validate, val_users, seed)
    report = EpochLoop(both, int(p["epochs"]), hook, eval_every, patience, label, max_seconds).run(
        train_one_epoch
    )
    report.device = str(dev)

    both.eval()
    check = HistoryBatch.from_histories(hist, np.flatnonzero(hist.lengths() > 0)[:64], max_len=200)
    reference = torch_scores(check)
    item_emb = item_matrix().cpu().numpy()
    with tempfile.TemporaryDirectory() as tmp:
        path = export_onnx(
            users, torch.zeros(2, max_len, dtype=torch.long), Path(tmp) / "encoder.onnx", "seq", "user"
        )
        out = SequenceEncoderModel(label=label, family="two-tower", arch="twotower", **p)
        out.attach(path, item_emb)
    users.to(dev)
    report.parity_max_abs_diff = assert_parity(reference, out.score(check), f"{label} ONNX export")
    out.meta.update(
        arch="twotower",
        text_features=feats["text"] is not None,
        cold_items=int((has_id == 0).sum()),
        training=report.to_json(),
    )
    return out, report
