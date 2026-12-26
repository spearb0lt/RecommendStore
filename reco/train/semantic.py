"""Training for generative retrieval over semantic IDs (the served side is reco/models/semantic.py).

Two steps:

1. Semantic IDs. Residual k-means over the items' text embeddings gives every item `levels` codes;
   one more code separates items whose codes collide. Only catalog text goes in, no interaction, so
   the same IDs are valid for every split.
2. A Transformer encoder-decoder. The encoder reads the codes of the last `max_len` items of a
   history; the decoder writes the codes of the next item, each code with a softmax over its own
   codebook only. Every event of every user with at least one event before it is a training
   example (the "sliding window" that Snap's GRID handbook, arXiv 2507.22224, found the model needs;
   the same study found an encoder-decoder ahead of a decoder-only model and no gain from a user
   token, which this model has none of anyway: it reads a history, never a user id).

Sizes follow the TIGER paper where the laptop allows: three codes of 256 plus the collision code,
model width 128, four layers on each side. The paper's content encoder is Sentence-T5 (768
dimensions) and its codes come from an RQ-VAE; here the encoder is the project's sentence-embedding
model (384 dimensions) and the codes come from residual k-means.

Validation during training and the final scores both run the beam search of the served module; in
training its encode and decode are the PyTorch model, afterwards the exported ONNX graphs.
"""

from __future__ import annotations

import math
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from reco import config
from reco.data.store import TRAIN, Dataset
from reco.models.base import HistoryBatch
from reco.models.semantic import (
    BOS,
    FIRST,
    CodeIndex,
    SemanticIDModel,
    generate,
    residual_kmeans,
    scores_from_beams,
    with_collision_code,
)
from reco.train.common import EpochLoop, FitReport, log, pick_device, seed_everything, validation_hook
from reco.train.export import OPSET, assert_parity

TEXT_EMBEDDINGS = config.ARTIFACTS / "embeddings" / "text.npy"

SEMANTIC_DEFAULTS: dict[str, Any] = {
    "levels": 3,
    "codebook": 256,
    "kmeans_iters": 25,
    "d": 128,
    "n_heads": 4,
    "enc_layers": 4,
    "dec_layers": 4,
    "ff_mult": 4,
    "dropout": 0.1,
    "max_len": 20,
    "beam": 100,
    "val_beam": 30,
    "lr": 1e-3,
    "weight_decay": 0.01,
    "batch_size": 512,
    "epoch_examples": 2_000_000,
    "epochs": 30,
}


# --------------------------------------------------------------------------------------
# semantic IDs
# --------------------------------------------------------------------------------------


def build_ids(embeddings: np.ndarray, p: dict[str, Any], seed: int = 0) -> tuple[CodeIndex, dict[str, Any]]:
    """Codes for every item from its content embedding, and what the quantisation did."""
    levels, k = int(p["levels"]), int(p["codebook"])
    _, codes, left = residual_kmeans(embeddings, levels, k, int(p["kmeans_iters"]), seed)
    full = with_collision_code(codes)
    sizes = np.array([k] * levels + [int(full[:, -1].max()) + 1], dtype=np.int64)
    index = CodeIndex.build(full, sizes)
    groups = np.unique(codes, axis=0, return_counts=True)[1]
    stats = {
        "levels": levels,
        "codebook": k,
        "variance_left_after_each_level": [round(v, 4) for v in left],
        "distinct_tuples": len(groups),
        "items_sharing_a_tuple": int((groups[groups > 1]).sum()),
        "largest_collision_group": int(groups.max()),
        "codes_used_per_level": [len(np.unique(codes[:, level])) for level in range(levels)],
    }
    return index, stats


# --------------------------------------------------------------------------------------
# modules (explicit masks and plain ops, so the graphs export to ONNX as they are)
# --------------------------------------------------------------------------------------


class _Attention(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float) -> None:
        super().__init__()
        assert d % heads == 0, "d must be divisible by n_heads"
        self.heads = heads
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, y: torch.Tensor, allow: torch.Tensor) -> torch.Tensor:
        """x [B, T, d] asks, y [B, S, d] answers, allow [B, T, S] says which answers a row may read."""
        b, t, d = x.shape
        s = y.shape[1]
        dh = d // self.heads
        q = self.q(x).reshape(b, t, self.heads, dh).transpose(1, 2)
        kv = self.kv(y).reshape(b, s, 2, self.heads, dh).permute(2, 0, 3, 1, 4)
        att = torch.matmul(q, kv[0].transpose(-1, -2)) / math.sqrt(dh)
        att = att.masked_fill(~allow.unsqueeze(1), -1e9 if att.dtype == torch.float32 else -1e4)
        att = self.drop(torch.softmax(att, dim=-1))
        return self.out(torch.matmul(att, kv[1]).transpose(1, 2).reshape(b, t, d))


class _FeedForward(nn.Module):
    def __init__(self, d: int, ff_mult: int, dropout: float) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.a = nn.Linear(d, ff_mult * d)
        self.b = nn.Linear(ff_mult * d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.b(F.gelu(self.a(self.ln(x)))))


class _EncoderBlock(nn.Module):
    def __init__(self, d: int, heads: int, ff_mult: int, dropout: float) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.att = _Attention(d, heads, dropout)
        self.ff = _FeedForward(d, ff_mult, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, allow: torch.Tensor) -> torch.Tensor:
        h = self.ln(x)
        return self.ff(x + self.drop(self.att(h, h, allow)))


class _DecoderBlock(nn.Module):
    def __init__(self, d: int, heads: int, ff_mult: int, dropout: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.own = _Attention(d, heads, dropout)
        self.ln2 = nn.LayerNorm(d)
        self.cross = _Attention(d, heads, dropout)
        self.ff = _FeedForward(d, ff_mult, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, memory: torch.Tensor, causal: torch.Tensor, readable: torch.Tensor
    ) -> torch.Tensor:
        """One prefix per row of the batch. `SemanticSeq2Seq.decode_beams` applies the same three
        steps with several prefixes per history; a test holds the two to the same numbers."""
        h = self.ln1(x)
        x = x + self.drop(self.own(h, h, causal))
        x = x + self.drop(self.cross(self.ln2(x), memory, readable))
        return self.ff(x)


class SemanticSeq2Seq(nn.Module):
    """src [B, S] tokens of the history (right-aligned, 0 = padding) and prefix [B, L] (BOS, then the
    codes written so far) to logits [B, L, V]; logits[:, l] scores the code at position l."""

    def __init__(self, vocab: int, width: int, p: dict[str, Any]) -> None:
        super().__init__()
        d, heads, ff, drop = int(p["d"]), int(p["n_heads"]), int(p["ff_mult"]), float(p["dropout"])
        self.width = width
        self.src_len = int(p["max_len"]) * width
        self.scale = math.sqrt(d)
        self.tok = nn.Embedding(vocab, d, padding_idx=0)
        self.src_pos = nn.Embedding(self.src_len, d)
        self.out_pos = nn.Embedding(width, d)
        self.drop = nn.Dropout(drop)
        self.enc = nn.ModuleList(_EncoderBlock(d, heads, ff, drop) for _ in range(int(p["enc_layers"])))
        self.enc_ln = nn.LayerNorm(d)
        self.dec = nn.ModuleList(_DecoderBlock(d, heads, ff, drop) for _ in range(int(p["dec_layers"])))
        self.dec_ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)
        # masks as constants: ONNX Runtime has no boolean EyeLike
        self.register_buffer("causal", torch.ones(width, width, dtype=torch.bool).tril(), persistent=False)
        self.register_buffer("diagonal", torch.eye(self.src_len, dtype=torch.bool), persistent=False)
        for emb in (self.tok, self.src_pos, self.out_pos):
            nn.init.normal_(emb.weight, std=0.02)
        with torch.no_grad():
            self.tok.weight[0].zero_()

    def encode(self, src: torch.Tensor) -> torch.Tensor:
        """S may be shorter than max_len * width (leading padding trimmed): the history is
        right-aligned, so positions are taken from the end of the table."""
        s = src.shape[1]
        real = src.ne(0)
        x = self.tok(src) * self.scale + self.src_pos.weight[self.src_len - s :]
        x = self.drop(x) * real.unsqueeze(-1)
        # a position reads the real positions; the diagonal keeps a padded row finite
        allow = real.unsqueeze(1) | self.diagonal[:s, :s].unsqueeze(0)
        for block in self.enc:
            x = block(x, allow) * real.unsqueeze(-1)
        return self.enc_ln(x)

    def decode(self, memory: torch.Tensor, src: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        """prefix [B, L]: one prefix per history, as in training."""
        return self.decode_beams(memory, src, prefix.unsqueeze(1)).squeeze(1)

    def decode_beams(self, memory: torch.Tensor, src: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        """prefix [B, A, P] (A prefixes per history, the first P <= L positions) to logits [B, A, P, V].

        The A prefixes of a history read the same memory. Self-attention runs with the prefixes as
        rows of a batch; cross-attention runs with all A * P positions of a history as one sequence
        of queries, so the memory's keys and values are projected once per history and layer. For
        a search of 100 beams that projection was three quarters of the decoder's arithmetic.
        """
        b, a, p = prefix.shape
        x = self.drop(self.tok(prefix) * self.scale + self.out_pos.weight[:p])
        d = x.shape[-1]
        causal = self.causal[:p, :p].unsqueeze(0)
        readable = src.ne(0).unsqueeze(1)
        for block in self.dec:
            h = block.ln1(x).reshape(b * a, p, d)
            x = x + block.drop(block.own(h, h, causal)).reshape(b, a, p, d)
            q = block.ln2(x).reshape(b, a * p, d)
            x = x + block.drop(block.cross(q, memory, readable)).reshape(b, a, p, d)
            x = block.ff(x)
        return self.head(self.dec_ln(x))

    def forward(self, src: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(src), src, prefix)


class _Encode(nn.Module):
    def __init__(self, net: SemanticSeq2Seq) -> None:
        super().__init__()
        self.net = net

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        return self.net.encode(src)


class _Decode(nn.Module):
    def __init__(self, net: SemanticSeq2Seq) -> None:
        super().__init__()
        self.net = net

    def forward(self, memory: torch.Tensor, src: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        return self.net.decode_beams(memory, src, prefix)


# --------------------------------------------------------------------------------------
# torch-backed search (validation during training) and export
# --------------------------------------------------------------------------------------


def torch_callables(net: SemanticSeq2Seq, device: torch.device):
    """encode and decode with the interface of the served model, computed by the PyTorch module."""

    def encode(src: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return net.encode(torch.from_numpy(src).to(device)).float().cpu().numpy()

    def decode(memory: np.ndarray, src: np.ndarray, prefix: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            out = net.decode_beams(
                torch.from_numpy(memory).to(device),
                torch.from_numpy(src).to(device),
                torch.from_numpy(prefix).to(device),
            )
        return out.float().cpu().numpy()

    return encode, decode


def torch_scores(
    net: SemanticSeq2Seq, index: CodeIndex, batch: HistoryBatch, p: dict[str, Any], device: torch.device
) -> np.ndarray:
    encode, decode = torch_callables(net, device)
    items, scores = generate(encode, decode, index, batch, p, beam=int(p["val_beam"]))
    out = scores_from_beams(items, scores, len(index.codes))
    out[np.fromiter((len(x) == 0 for x in batch.items), dtype=bool, count=len(batch))] = 0.0
    return out


def _export(
    module: nn.Module,
    example: tuple[torch.Tensor, ...],
    path: Path,
    inputs: list[str],
    output: str,
    more_axes: dict[str, dict[int, str]] | None = None,
):
    axes = {name: {0: "batch"} for name in [*inputs, output]}
    for name, extra in (more_axes or {}).items():
        axes[name] = {**axes[name], **extra}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            module.cpu().eval(),
            example,
            str(path),
            input_names=inputs,
            output_names=[output],
            dynamic_axes=axes,
            opset_version=OPSET,
            do_constant_folding=True,
            dynamo=False,
        )
    return path


def to_serving(
    net: SemanticSeq2Seq,
    index: CodeIndex,
    label: str,
    params: dict[str, Any],
    check_batch: HistoryBatch | None = None,
) -> tuple[SemanticIDModel, float | None]:
    """Export both graphs and wrap them in the serving class. Returns (model, parity difference):
    the largest difference between PyTorch and ONNX in the encoder's output and in the decoder's
    logits for a real batch, relative to the largest value (see `assert_parity`)."""
    device = next(net.parameters()).device
    width, d = index.length, int(params["d"])
    src_len = int(params["max_len"]) * width
    cpu = net.cpu().eval()
    with tempfile.TemporaryDirectory() as tmp:
        enc = _export(
            _Encode(cpu),
            (torch.zeros(2, src_len, dtype=torch.long),),
            Path(tmp) / "e.onnx",
            ["src"],
            "memory",
        )
        dec = export_decoder(cpu, Path(tmp) / "d.onnx", src_len, d, width)
        model = SemanticIDModel(label=label, **params)
        model.attach(enc, dec, index.codes, index.sizes)
    diff = None
    if check_batch is not None and len(check_batch):
        src = index.history_tokens(check_batch, int(params["max_len"]))
        targets = np.array([seq[-1] if len(seq) else 0 for seq in check_batch.items], dtype=np.int64)
        one = np.concatenate(
            [np.full((len(src), 1), BOS, dtype=np.int64), index.tokens[targets][:, :-1]], axis=1
        )
        # several prefixes per history, as the search sends them: the target's and two other items'
        others = index.tokens[(targets[:, None] + np.array([1, 7])) % len(index.tokens)][:, :, :-1]
        many = np.concatenate(
            [one[:, None, :], np.concatenate([np.full_like(others[:, :, :1], BOS), others], axis=2)], axis=1
        )
        encode, decode = torch_callables(cpu, torch.device("cpu"))
        memory = encode(src)
        diff = max(
            assert_parity(memory, model.encode(src), f"{label} encoder export"),
            assert_parity(
                decode(memory, src, many), model.decode(memory, src, many), f"{label} decoder export"
            ),
            assert_parity(
                decode(memory, src, many[:, :1, :2]),
                model.decode(memory, src, many[:, :1, :2]),
                f"{label} decoder export, short prefix",
            ),
        )
    net.to(device)
    return model, diff


def export_decoder(net: SemanticSeq2Seq, path: Path, src_len: int, d: int, width: int) -> Path:
    """decoder.onnx: memory [B, S, d], src [B, S], prefix [B, A, P] -> logits [B, A, P, V], with the
    number of histories, of prefixes per history and of positions written all free."""
    return _export(
        _Decode(net),
        (
            torch.zeros(2, src_len, d),
            torch.zeros(2, src_len, dtype=torch.long),
            torch.zeros(2, 3, width, dtype=torch.long),
        ),
        path,
        ["memory", "src", "prefix"],
        "logits",
        {"prefix": {1: "beams", 2: "written"}, "logits": {1: "beams", 2: "written"}},
    )


# --------------------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------------------


def fit_semantic(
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
    embeddings: np.ndarray | None = None,
) -> tuple[SemanticIDModel, FitReport]:
    """Train on interactions with split <= upto and return the serving model.

    `embeddings` [n_items, any] are the content vectors the IDs are cut from; by default the text
    embeddings written by `reco train embed-text`.
    """
    p = {**SEMANTIC_DEFAULTS, **(params or {})}
    label = label or "semantic_ids"
    seed_everything(seed)
    dev = pick_device(device)
    if embeddings is None:
        assert TEXT_EMBEDDINGS.exists(), "no text embeddings: run `reco train embed-text` first"
        embeddings = np.load(TEXT_EMBEDDINGS)
    assert embeddings.shape[0] == ds.n_items, "content embeddings do not match the catalog"

    index, id_stats = build_ids(np.asarray(embeddings, dtype=np.float32), p, seed)
    width, max_len = index.length, int(p["max_len"])
    log(
        f"{label}: semantic IDs {id_stats['levels']} x {id_stats['codebook']}, "
        f"{id_stats['distinct_tuples']:,} distinct tuples for {ds.n_items:,} items, largest collision "
        f"group {id_stats['largest_collision_group']}, variance left {id_stats['variance_left_after_each_level']}"
    )

    hist = ds.histories(upto)
    lens = hist.lengths()
    starts = np.repeat(hist.indptr[:-1], lens)
    events = np.flatnonzero(np.arange(len(hist.items)) - starts >= 1)  # events with something before them
    log(f"{label}: {len(events):,} training examples (every event with a history), device {dev}")
    assert len(events), "no user has two interactions"

    items_t = torch.from_numpy(hist.items.astype(np.int64)).to(dev)
    starts_t = torch.from_numpy(starts.astype(np.int64)).to(dev)
    tokens_t = torch.from_numpy(index.tokens).to(dev)
    back = torch.arange(max_len, 0, -1, device=dev).unsqueeze(0)  # max_len ... 1 events back
    bounds = [
        (FIRST + int(o), FIRST + int(o) + int(s)) for o, s in zip(index.offsets, index.sizes, strict=True)
    ]

    net = SemanticSeq2Seq(index.vocab, width, p).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=float(p["lr"]), weight_decay=float(p["weight_decay"]))
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    rng = np.random.default_rng(seed)
    per_epoch = min(len(events), int(p["epoch_examples"]))

    def train_one_epoch(_: int) -> float:
        chosen = rng.choice(events, size=per_epoch, replace=False) if per_epoch < len(events) else events
        order = rng.permutation(len(chosen))
        total, count = 0.0, 0
        for a in range(0, len(order), int(p["batch_size"])):
            at = torch.from_numpy(chosen[order[a : a + int(p["batch_size"])]]).to(dev)
            idx = at.unsqueeze(1) - back
            seen = idx >= starts_t[at].unsqueeze(1)
            src = (tokens_t[items_t[idx.clamp(min=0)]] * seen.unsqueeze(-1)).reshape(len(at), max_len * width)
            first = int(torch.nonzero(src.ne(0).any(dim=0))[0]) // width * width  # trim all-padding items
            src = src[:, first:]
            target = tokens_t[items_t[at]]
            prefix = torch.cat([torch.full_like(target[:, :1], BOS), target[:, :-1]], dim=1)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                logits = net(src, prefix)
                loss = sum(
                    F.cross_entropy(logits[:, level, lo:hi].float(), target[:, level] - lo)
                    for level, (lo, hi) in enumerate(bounds)
                ) / len(bounds)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                net.tok.weight[0].zero_()
            total += float(loss.detach()) * len(at)
            count += len(at)
        return total / max(count, 1)

    hook = validation_hook(lambda b: torch_scores(net, index, b, p, dev), ds, upto, validate, val_users, seed)
    loop = EpochLoop(net, int(p["epochs"]), hook, eval_every, patience, label, max_seconds)
    report = loop.run(train_one_epoch)
    report.device = str(dev)

    check_users = np.flatnonzero(lens > 0)[:64]
    check = HistoryBatch.from_histories(hist, check_users, max_len=200)
    model, diff = to_serving(net, index, label, p, check)
    report.parity_max_abs_diff = diff
    model.meta.update(arch="semantic_ids", semantic_ids=id_stats, training=report.to_json())
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return model, report


# --------------------------------------------------------------------------------------
# converting a decoder exported with one prefix per row
# --------------------------------------------------------------------------------------

_DECODER_PARTS = ("tok.", "out_pos.", "dec.", "dec_ln.", "head.")


def decoder_state_from_onnx(decoder: bytes) -> dict[str, np.ndarray]:
    """The decoder's parameters, by their PyTorch names, read back from an exported decoder.onnx.

    The exporter keeps the names of embeddings, layer norms and biases. A linear layer's matrix is
    stored transposed under a generated name as the constant of a MatMul whose result is added to
    the bias, so it is found from its bias.
    """
    import onnx
    from onnx import numpy_helper

    graph = onnx.load_from_string(decoder).graph
    init = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    made_by = {out: node for node in graph.node for out in node.output}
    state = {name.removeprefix("net."): value for name, value in init.items() if name.startswith("net.")}
    for node in graph.node:
        if node.op_type != "Add":
            continue
        bias = next((n for n in node.input if n in init and n.endswith(".bias")), None)
        product = made_by.get(next((n for n in node.input if n != bias), ""))
        if bias is None or product is None or product.op_type != "MatMul":
            continue
        matrix = next((n for n in product.input if n in init), None)
        if matrix is not None:
            state[bias.removeprefix("net.").removesuffix("bias") + "weight"] = init[matrix].T
    return state


def upgrade_decoder(path: Path, backup: Path | None = None) -> float:
    """Rewrite the decoder.onnx of a model saved with one prefix per row into the form the search
    uses now (the beams of a history share its memory). The weights are read from the old graph,
    and the new graph must reproduce the old one's logits on real histories before it is written.
    Returns the largest absolute difference between the two graphs' logits. The encoder is not touched.
    """
    import json

    import onnxruntime as ort

    path = Path(path)
    old_bytes = (path / "decoder.onnx").read_bytes()
    old = ort.InferenceSession(old_bytes, providers=["CPUExecutionProvider"])
    rank = {i.name: len(i.shape) for i in old.get_inputs()}["prefix"]
    if rank == 3:
        raise ValueError(f"{path}: the decoder already takes the beams of a history together")
    info = json.loads((path / "model.json").read_text(encoding="utf-8"))
    p = {**SEMANTIC_DEFAULTS, **info["params"]}
    with np.load(path / "codes.npz") as z:
        index = CodeIndex.build(z["codes"], z["sizes"])
    width, d, src_len = index.length, int(p["d"]), int(p["max_len"]) * index.length

    net = SemanticSeq2Seq(index.vocab, width, p).eval()
    state = decoder_state_from_onnx(old_bytes)
    own = net.state_dict()
    wanted = [k for k in own if k.startswith(_DECODER_PARTS)]
    missing = [k for k in wanted if k not in state]
    wrong = [k for k in wanted if k in state and tuple(state[k].shape) != tuple(own[k].shape)]
    if missing or wrong:
        raise ValueError(f"{path}: decoder weights not recovered (missing {missing}, wrong shape {wrong})")
    net.load_state_dict({k: torch.from_numpy(np.array(state[k])) for k in wanted}, strict=False)

    rng = np.random.default_rng(0)
    longest = min(6, int(p["max_len"]))
    items = rng.integers(0, len(index.codes), size=(16, longest))
    src = np.zeros((16, src_len), dtype=np.int64)
    for row, seq in enumerate(items):  # histories of 1 to 6 items, right-aligned like the served ones
        seq = seq[: 1 + row % longest]
        src[row, src_len - len(seq) * width :] = index.tokens[seq].reshape(-1)
    memory = rng.normal(size=(16, src_len, d)).astype(np.float32)
    targets = rng.integers(0, len(index.codes), size=(16, 5))
    prefix = np.concatenate(
        [np.full((16, 5, 1), BOS, dtype=np.int64), index.tokens[targets][:, :, :-1]], axis=2
    )
    feed = {
        "memory": np.repeat(memory, 5, axis=0),
        "src": np.repeat(src, 5, axis=0),
        "prefix": prefix.reshape(16 * 5, width),
    }
    before = old.run(["logits"], feed)[0].reshape(16, 5, width, -1)
    assert np.isfinite(before).all() and float(before.std()) > 0.0, "the old graph gives no usable logits"
    with tempfile.TemporaryDirectory() as tmp:
        new_bytes = export_decoder(net, Path(tmp) / "d.onnx", src_len, d, width).read_bytes()
    new = ort.InferenceSession(new_bytes, providers=["CPUExecutionProvider"])
    after = new.run(["logits"], {"memory": memory, "src": src, "prefix": prefix})[0]
    diff = assert_parity(before, after, f"{path.name} decoder conversion")
    short = new.run(["logits"], {"memory": memory, "src": src, "prefix": prefix[:, :, :2]})[0]
    diff = max(diff, assert_parity(before[:, :, :2], short, f"{path.name} decoder conversion, short prefix"))
    if backup is not None:
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_bytes(old_bytes)
    (path / "decoder.onnx").write_bytes(new_bytes)
    return diff
