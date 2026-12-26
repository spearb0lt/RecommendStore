"""Generative retrieval over semantic IDs.

The idea (Rajput et al., NeurIPS 2023, "TIGER"): an item is not one id out of 48,000 but a short
tuple of codes computed from its content, and the recommender is a sequence model that reads the
codes of the history and writes the codes of the next item, one code at a time. Items whose content
is alike share a prefix and with it parameters; an item nobody has bought still has codes, so it can
be generated.

Semantic IDs here
    Residual k-means over the items' text embeddings: the first code is the nearest of K centroids,
    the second the nearest centroid of what the first left over, and so on for `levels` codes. Items
    that end up with the same tuple get one more code, 0, 1, 2, ..., that tells them apart (every
    item gets it, as in the paper). The paper learns the codes with an RQ-VAE; residual k-means is the
    variant Snap's GRID handbook (arXiv 2507.22224, CIKM 2025) found to work as well or better, and
    it needs no training loop. Nothing is taken from either code base.

The sequence model
    An encoder reads the history's codes, a decoder writes the next item's. It is trained in
    reco/train/semantic.py and exported as two ONNX graphs:

        encoder.onnx   src [B, S] int64, 0 = padding                         -> memory [B, S, d]
        decoder.onnx   memory [B, S, d], src [B, S], prefix [B, A, P] int64  -> logits [B, A, P, V]

    L = levels + 1 codes per item, S = max_len * L. `prefix` holds, for each of the A beams of a
    history, BOS and the codes written so far (P <= L positions); `logits[:, :, l]` scores the code
    at position l and reads positions up to l only. The beams of one history share its memory: the
    decoder projects the memory for cross-attention once per history, not once per beam, which is
    most of the cost of a search (measured in docs/semantic-ids.md).

Tokens: 0 padding, 1 BOS, then one block per code position: code c at position l is
`2 + offset[l] + c`.

Serving: a beam search over the code positions, restricted to tuples that belong to an item, so
every beam ends in an item. `score()` gives the items the beam reached their log-probability and
every other item minus infinity, which is what the learned ranker does with items outside its
candidates. This module imports NumPy and ONNX Runtime only.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from reco.data.store import Dataset
from reco.models.base import HistoryBatch, Recommender

PAD, BOS, FIRST = 0, 1, 2

Encode = Callable[[np.ndarray], np.ndarray]
Decode = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


# --------------------------------------------------------------------------------------
# semantic IDs
# --------------------------------------------------------------------------------------


def kmeans(x: np.ndarray, k: int, iters: int = 25, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Lloyd's k-means with k-means++ seeding. Returns (centroids [k, d], assignment [n]).

    With fewer distinct points than k the spare centroids stay where they were seeded and receive
    no point. An emptied cluster is moved onto the point that is farthest from its centroid.
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    n = len(x)
    k = int(min(k, n))
    rng = np.random.default_rng(seed)
    sq = (x * x).sum(axis=1)

    def distances(c: np.ndarray) -> np.ndarray:
        return np.maximum(sq[:, None] - 2.0 * (x @ c.T) + (c * c).sum(axis=1)[None, :], 0.0)

    centroids = np.empty((k, x.shape[1]), dtype=np.float32)
    centroids[0] = x[rng.integers(n)]
    nearest = distances(centroids[:1])[:, 0]
    for j in range(1, k):
        total = float(nearest.sum())
        pick = rng.choice(n, p=nearest / total) if total > 0 else rng.integers(n)
        centroids[j] = x[pick]
        nearest = np.minimum(nearest, distances(centroids[j : j + 1])[:, 0])

    assign = np.zeros(n, dtype=np.int64)
    for _ in range(max(1, iters)):
        dist = distances(centroids)
        new = dist.argmin(axis=1)
        own = dist[np.arange(n), new]
        counts = np.bincount(new, minlength=k)
        for empty in np.flatnonzero(counts == 0):
            far = int(own.argmax())
            if own[far] <= 0:
                break  # every point sits on its centroid: fewer distinct points than clusters
            counts[new[far]] -= 1
            new[far], own[far] = empty, 0.0
            counts[empty] = 1
        sums = np.zeros_like(centroids, dtype=np.float64)
        np.add.at(sums, new, x)
        filled = counts > 0
        centroids[filled] = (sums[filled] / counts[filled, None]).astype(np.float32)
        if np.array_equal(new, assign):
            break
        assign = new
    return centroids, assign


def residual_kmeans(
    x: np.ndarray, levels: int = 3, k: int = 256, iters: int = 25, seed: int = 0
) -> tuple[list[np.ndarray], np.ndarray, list[float]]:
    """Codes [n, levels], the codebooks, and the share of variance left after each level."""
    residual = np.ascontiguousarray(x, dtype=np.float32).copy()
    total = float(((residual - residual.mean(axis=0)) ** 2).sum()) or 1.0
    residual -= residual.mean(axis=0)
    books: list[np.ndarray] = []
    codes = np.zeros((len(x), levels), dtype=np.int32)
    left: list[float] = []
    for level in range(levels):
        centroids, assign = kmeans(residual, k, iters=iters, seed=seed + level)
        books.append(centroids)
        codes[:, level] = assign
        residual -= centroids[assign]
        left.append(float((residual**2).sum()) / total)
    return books, codes, left


def with_collision_code(codes: np.ndarray) -> np.ndarray:
    """Append the code that tells apart items with the same tuple: 0, 1, 2, ... in item order."""
    codes = np.asarray(codes, dtype=np.int32)
    _, group = np.unique(codes, axis=0, return_inverse=True)
    group = np.asarray(group).ravel()
    order = np.argsort(group, kind="stable")
    sorted_group = group[order]
    starts = np.flatnonzero(np.r_[True, sorted_group[1:] != sorted_group[:-1]])
    rank_sorted = np.arange(len(codes)) - np.repeat(starts, np.diff(np.r_[starts, len(codes)]))
    rank = np.empty(len(codes), dtype=np.int32)
    rank[order] = rank_sorted
    return np.concatenate([codes, rank[:, None]], axis=1)


@dataclass
class CodeIndex:
    """The valid code tuples, for restricting a search to them.

    A prefix of length l is named by its position among the sorted prefixes of that length (the
    empty prefix is 0). `keys[l]` holds `prefix * sizes[l] + code` for every prefix of length l + 1
    that some item has, sorted, so "is this code allowed after this prefix" is one binary search,
    and the position found is the name of the longer prefix.
    """

    codes: np.ndarray  # [n_items, L] int32
    sizes: np.ndarray  # [L] int64, codes at position l are below sizes[l]
    offsets: np.ndarray  # [L] int64, token of code c at position l = FIRST + offsets[l] + c
    keys: list[np.ndarray]
    item_of_leaf: np.ndarray  # [n_items] int64
    tokens: np.ndarray  # [n_items, L] int64

    @property
    def length(self) -> int:
        return int(self.codes.shape[1])

    @property
    def vocab(self) -> int:
        return int(FIRST + self.sizes.sum())

    @classmethod
    def build(cls, codes: np.ndarray, sizes: np.ndarray | None = None) -> CodeIndex:
        codes = np.asarray(codes, dtype=np.int32)
        assert codes.ndim == 2 and len(codes) and codes.min() >= 0
        if sizes is None:
            sizes = codes.max(axis=0).astype(np.int64) + 1
        sizes = np.asarray(sizes, dtype=np.int64)
        assert (codes.max(axis=0) < sizes).all(), "a code is outside its codebook"
        offsets = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64)
        prefix = np.zeros(len(codes), dtype=np.int64)
        keys: list[np.ndarray] = []
        for level in range(codes.shape[1]):
            key = prefix * sizes[level] + codes[:, level]
            uniq, inverse = np.unique(key, return_inverse=True)
            keys.append(uniq.astype(np.int64))
            prefix = np.asarray(inverse).ravel().astype(np.int64)
        assert len(keys[-1]) == len(codes), "two items share a semantic ID; add the collision code"
        item_of_leaf = np.empty(len(codes), dtype=np.int64)
        item_of_leaf[prefix] = np.arange(len(codes))
        tokens = FIRST + offsets[None, :] + codes.astype(np.int64)
        return cls(codes, sizes, offsets, keys, item_of_leaf, tokens)

    def restricted_to(self, items: np.ndarray) -> CodeIndex:
        """The same codebooks with only the tuples of `items` valid: a search over it returns these
        items (by their index in the full catalog) and nothing else. Histories are still written
        with every item's tokens."""
        items = np.asarray(items, dtype=np.int64)
        assert items.ndim == 1 and len(items) and len(np.unique(items)) == len(items)
        part = CodeIndex.build(self.codes[items], self.sizes)
        return CodeIndex(
            self.codes, self.sizes, self.offsets, part.keys, items[part.item_of_leaf], self.tokens
        )

    def history_tokens(self, batch: HistoryBatch, max_len: int) -> np.ndarray:
        """[B, max_len * L] int64, right-aligned, 0 = padding: the codes of the last `max_len` items."""
        width = self.length
        out = np.zeros((len(batch), max_len * width), dtype=np.int64)
        for row, seq in enumerate(batch.items):
            if len(seq):
                tail = np.asarray(seq[-max_len:], dtype=np.int64)
                out[row, (max_len - len(tail)) * width :] = self.tokens[tail].ravel()
        return out


# --------------------------------------------------------------------------------------
# search
# --------------------------------------------------------------------------------------


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def beam_search(
    encode: Encode, decode: Decode, index: CodeIndex, src: np.ndarray, beam: int
) -> tuple[np.ndarray, np.ndarray]:
    """The `beam` most probable items for each row of `src`, among valid code tuples.

    Returns (items [B, beam] int64, log-probabilities [B, beam] float32), best first. Where fewer
    than `beam` tuples are reachable the row is filled with item -1 and minus infinity.
    """
    n, width = len(src), index.length
    memory = encode(src)
    prefix_id = np.zeros((n, 1), dtype=np.int64)
    score = np.zeros((n, 1), dtype=np.float64)
    written = np.zeros((n, 1, width), dtype=np.int64)  # decoder input: BOS, then the codes so far
    written[:, :, 0] = BOS
    for level in range(width):
        alive = prefix_id.shape[1]
        size = int(index.sizes[level])
        lo = FIRST + int(index.offsets[level])
        # only the positions written so far go in: the code at `level` reads nothing after it
        logits = decode(memory, src, np.ascontiguousarray(written[:, :, : level + 1]))[
            :, :, level, lo : lo + size
        ]
        total = score[:, :, None] + _log_softmax(logits)
        key = prefix_id[:, :, None] * size + np.arange(size, dtype=np.int64)[None, None, :]
        keys = index.keys[level]
        found = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
        total[(keys[found] != key) | ~np.isfinite(score)[:, :, None]] = -np.inf
        flat = total.reshape(n, alive * size)
        keep = min(beam, alive * size)
        part = np.argpartition(-flat, keep - 1, axis=1)[:, :keep]
        order = np.argsort(-np.take_along_axis(flat, part, axis=1), axis=1, kind="stable")
        chosen = np.take_along_axis(part, order, axis=1)
        parent, code = chosen // size, chosen % size
        score = np.take_along_axis(flat, chosen, axis=1)
        prefix_id = np.take_along_axis(found.reshape(n, alive * size), chosen, axis=1)
        written = np.take_along_axis(written, parent[:, :, None], axis=1)
        if level + 1 < width:
            written[:, :, level + 1] = lo + code
    items = np.where(np.isfinite(score), index.item_of_leaf[prefix_id], -1)
    if items.shape[1] < beam:
        pad = beam - items.shape[1]
        items = np.pad(items, ((0, 0), (0, pad)), constant_values=-1)
        score = np.pad(score, ((0, 0), (0, pad)), constant_values=-np.inf)
    return items, score.astype(np.float32)


def scores_from_beams(items: np.ndarray, scores: np.ndarray, n_items: int) -> np.ndarray:
    out = np.full((len(items), n_items), -np.inf, dtype=np.float32)
    rows, cols = np.nonzero(items >= 0)
    out[rows, items[rows, cols]] = scores[rows, cols]
    return out


# --------------------------------------------------------------------------------------
# the served model
# --------------------------------------------------------------------------------------


class SemanticIDModel(Recommender):
    """Encoder-decoder over semantic IDs, served by a beam search restricted to real items."""

    name = "semantic_ids"
    family = "generative"
    needs_torch_to_fit = True

    def __init__(self, label: str = "semantic_ids", max_len: int = 20, beam: int = 100, **p: Any) -> None:
        super().__init__(label=label, max_len=max_len, beam=beam, **p)
        self.name = label
        self.index: CodeIndex | None = None
        self._enc_bytes: bytes | None = None
        self._dec_bytes: bytes | None = None
        self._enc = None
        self._dec = None

    def fit(self, ds: Dataset, upto: int = 0) -> SemanticIDModel:
        raise RuntimeError(f"{self.name} is trained by reco.train; load an exported artifact instead")

    def attach(
        self, encoder: Path, decoder: Path, codes: np.ndarray, sizes: np.ndarray | None = None
    ) -> SemanticIDModel:
        self._enc_bytes = Path(encoder).read_bytes()
        self._dec_bytes = Path(decoder).read_bytes()
        self.index = CodeIndex.build(codes, sizes)
        self.n_items = len(self.index.codes)
        self._enc = self._dec = None
        return self

    def _sessions(self):
        if self._enc is None or self._dec is None:
            from reco.models.onnx_models import _session

            assert self._enc_bytes is not None and self._dec_bytes is not None, "no model attached"
            dec = _session(self._dec_bytes)
            rank = {i.name: len(i.shape) for i in dec.get_inputs()}.get("prefix")
            if rank != 3:
                raise RuntimeError(
                    f"{self.name}: decoder.onnx takes one prefix per row (exported before the beams of a "
                    "history shared its memory). Convert it once with `reco train upgrade-semantic`."
                )
            self._enc = _session(self._enc_bytes)
            self._dec = dec
        return self._enc, self._dec

    def encode(self, src: np.ndarray) -> np.ndarray:
        return self._sessions()[0].run(["memory"], {"src": src})[0]

    def decode(self, memory: np.ndarray, src: np.ndarray, prefix: np.ndarray) -> np.ndarray:
        feed = {"memory": memory, "src": src, "prefix": prefix}
        return self._sessions()[1].run(["logits"], feed)[0]

    def generate(
        self, batch: HistoryBatch, beam: int | None = None, among: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Items and log-probabilities of the beam for every history; an empty history gets none.
        With `among`, the search may only write the tuples of those items."""
        assert self.index is not None, "model is not loaded"
        search = None if among is None else self.index.restricted_to(among)
        return generate(self.encode, self.decode, self.index, batch, self.params, beam, search=search)

    def score(self, batch: HistoryBatch) -> np.ndarray:
        items, scores = self.generate(batch)
        out = scores_from_beams(items, scores, self.n_items)
        empty = np.fromiter((len(x) == 0 for x in batch.items), dtype=bool, count=len(batch))
        out[empty] = 0.0  # no history: no signal, like the other sequence models
        return out

    def score_among(self, batch: HistoryBatch, items: np.ndarray) -> np.ndarray:
        """A beam search among `items` only: the model's own order of a part of the catalog (new
        items, one department). `score` cannot give it, because the unrestricted beams may hold
        none of these items. Columns follow `items`; what the beam did not reach is minus infinity."""
        items = np.asarray(items, dtype=np.int64)
        found, scores = self.generate(batch, among=items)
        column = np.full(self.n_items, -1, dtype=np.int64)
        column[items] = np.arange(len(items))
        out = np.full((len(batch), len(items)), -np.inf, dtype=np.float32)
        rows, cols = np.nonzero(found >= 0)
        out[rows, column[found[rows, cols]]] = scores[rows, cols]
        empty = np.fromiter((len(x) == 0 for x in batch.items), dtype=bool, count=len(batch))
        out[empty] = 0.0
        return out

    def _save(self, path: Path) -> None:
        assert self.index is not None and self._enc_bytes is not None and self._dec_bytes is not None
        (path / "encoder.onnx").write_bytes(self._enc_bytes)
        (path / "decoder.onnx").write_bytes(self._dec_bytes)
        np.savez_compressed(path / "codes.npz", codes=self.index.codes, sizes=self.index.sizes)

    def _load(self, path: Path) -> None:
        self._enc_bytes = (path / "encoder.onnx").read_bytes()
        self._dec_bytes = (path / "decoder.onnx").read_bytes()
        with np.load(path / "codes.npz") as z:
            self.index = CodeIndex.build(z["codes"], z["sizes"])
        self._enc = self._dec = None


def generate(
    encode: Encode,
    decode: Decode,
    index: CodeIndex,
    batch: HistoryBatch,
    params: dict[str, Any],
    beam: int | None = None,
    rows_per_call: int = 2048,
    search: CodeIndex | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Beam search for a batch of histories, `rows_per_call` beams (users times beam width) at a
    time so the decoder's output stays small. Shared by the served model and by training-time
    validation, which passes the PyTorch model's encode and decode. `search` is the index whose
    tuples may be written (`CodeIndex.restricted_to`); histories always use `index`."""
    width = int(beam or params.get("beam", 100))
    src = index.history_tokens(batch, int(params["max_len"]))
    has_history = np.flatnonzero((src != PAD).any(axis=1))
    items = np.full((len(batch), width), -1, dtype=np.int64)
    scores = np.full((len(batch), width), -np.inf, dtype=np.float32)
    step = max(1, rows_per_call // width)
    for start in range(0, len(has_history), step):
        rows = has_history[start : start + step]
        items[rows], scores[rows] = beam_search(encode, decode, search or index, src[rows], width)
    return items, scores
