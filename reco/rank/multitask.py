"""The multi-task ranker as it is served: feature rows in, funnel probabilities out. No PyTorch here.

Model 19 of PLAN.md. Training lives in `reco.train.multitask`; what it saves is

    model.onnx   input  `x`      float32 [B, C + D]: C categorical codes (stored as floats), then D raw
                                 dense features. Standardisation is inside the graph.
                 output `probs`  float32 [B, 2T]: T probabilities over the entry space, then the T
                                 conditional probabilities of the towers
    spec.json    `FeatureSpec`: the funnel stages, the feature names and the categorical cardinalities
    items.npz    `StoreItems`: the observable item table the store features are built from (only for a
                 model trained on the store catalog)

so scoring needs ONNX Runtime and NumPy only.

The funnel. A row is one entry event (an impression in the store, a product view in REES46). The
stages are nested: every later stage implies the earlier ones. Tower k estimates the probability of
stage k given stage k - 1, and the model's answer for stage k is the product of the towers up to k,
which is a probability over all entry events:

    store (simulated logs)   p(click), p(click, cart), p(click, cart, purchase)
    REES46 (benchmark)       p(cart), p(cart, purchase)          entry event = a product view

`store_features` builds the rows for the store from (history, candidate items, slot position) and is
the one implementation used both to write training rows from simulated logs and to score at serving
time. It reads only what a policy may know: popularity, price, categories and the mean rating.

Everything trained on simulated logs carries `simulated: true` in its spec, and the scorer repeats it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

ONNX_INPUT = "x"
ONNX_OUTPUT = "probs"
STORE_TASKS = ("click", "cart", "purchase")
BENCHMARK_TASKS = ("cart", "purchase")
MAX_POSITION = 12  # slots 0..11 get their own code; anything else is "unknown position"
N_PRICE_BANDS = 10
HISTORY_BUCKETS = (0, 2, 5, 10)  # right-closed edges: 0 | 1-2 | 3-5 | 6-10 | 11+

STORE_CATEGORICAL = ("cat_l1", "cat_leaf", "position", "price_band", "history_bucket")
STORE_DENSE = (
    "log_popularity",
    "rating",
    "log_price",
    "category_share",
    "shelf_share",
    "last_same_category",
    "last_same_shelf",
    "price_gap",
    "abs_price_gap",
    "price_gap_last",
    "history_len",
    "new_visitor",
)


@dataclass(frozen=True)
class FeatureSpec:
    """What a feature row means. Saved next to the model and next to every prepared dataset."""

    source: str  # "sim", "rees46", "rees46_electronics" or "synthetic"
    simulated: bool  # True when the labels come from the simulator or from a synthetic generator
    tasks: tuple[str, ...]  # funnel stages in order; each implies the one before
    entry: str  # what one row is
    cat_names: tuple[str, ...]
    cardinalities: tuple[int, ...]
    dense_names: tuple[str, ...]
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.cat_names) != len(self.cardinalities):
            raise ValueError("one cardinality per categorical feature")
        if not self.tasks:
            raise ValueError("a funnel needs at least one stage")

    @property
    def n_cat(self) -> int:
        return len(self.cat_names)

    @property
    def n_dense(self) -> int:
        return len(self.dense_names)

    @property
    def width(self) -> int:
        return self.n_cat + self.n_dense

    @property
    def feature_names(self) -> list[str]:
        return [*self.cat_names, *self.dense_names]

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> FeatureSpec:
        return cls(
            source=str(raw["source"]),
            simulated=bool(raw["simulated"]),
            tasks=tuple(raw["tasks"]),
            entry=str(raw["entry"]),
            cat_names=tuple(raw["cat_names"]),
            cardinalities=tuple(int(c) for c in raw["cardinalities"]),
            dense_names=tuple(raw["dense_names"]),
            meta=dict(raw.get("meta", {})),
        )

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=1), encoding="utf-8", newline="\n")
        return path

    @classmethod
    def load(cls, path: Path) -> FeatureSpec:
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


# --------------------------------------------------------------------------------------
# store features: (history, candidates, position) -> rows
# --------------------------------------------------------------------------------------


class CatalogItems(Protocol):
    """The observable part of a catalog (`reco.sim.world.PublicItems` has exactly these)."""

    pop: np.ndarray
    price: np.ndarray
    cat: np.ndarray
    cat_l1: np.ndarray
    rating: np.ndarray


@dataclass
class StoreItems:
    """Observable item table for the store features, with the catalog statistics the features use.

    The statistics (mean and spread of log popularity and log price, price-band edges) describe the
    catalog, not any outcome, so they carry no label information.
    """

    log_pop: np.ndarray  # [N] standardised log1p(popularity)
    log_price: np.ndarray  # [N] natural log of the price
    cat: np.ndarray  # [N] leaf category, 0-based
    cat_l1: np.ndarray  # [N] level-1 category, 0-based
    rating: np.ndarray  # [N] standardised shrunk mean rating
    price_edges: np.ndarray  # [N_PRICE_BANDS - 1] inner edges of the log-price bands

    @classmethod
    def from_catalog(cls, items: CatalogItems) -> StoreItems:
        log_pop = np.log1p(np.asarray(items.pop, dtype=np.float64))
        log_price = np.log(np.maximum(np.asarray(items.price, dtype=np.float64), 0.01))
        edges = np.quantile(log_price, np.linspace(0.0, 1.0, N_PRICE_BANDS + 1)[1:-1])
        return cls(
            log_pop=((log_pop - log_pop.mean()) / max(float(log_pop.std()), 1e-9)).astype(np.float32),
            log_price=log_price.astype(np.float32),
            cat=np.asarray(items.cat, dtype=np.int32),
            cat_l1=np.asarray(items.cat_l1, dtype=np.int32),
            rating=np.asarray(items.rating, dtype=np.float32),
            price_edges=edges.astype(np.float32),
        )

    @property
    def n_items(self) -> int:
        return len(self.log_pop)

    @property
    def cardinalities(self) -> tuple[int, ...]:
        """One per entry of STORE_CATEGORICAL. Code 0 of the two category features and of the position
        is reserved for "unknown"."""
        return (
            int(self.cat_l1.max()) + 2,
            int(self.cat.max()) + 2,
            MAX_POSITION + 1,
            N_PRICE_BANDS,
            len(HISTORY_BUCKETS) + 1,
        )

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{k: getattr(self, k) for k in self.__dataclass_fields__})
        return path

    @classmethod
    def load(cls, path: Path) -> StoreItems:
        with np.load(Path(path), allow_pickle=False) as z:
            return cls(**{k: z[k] for k in cls.__dataclass_fields__})


def store_features(
    items: StoreItems, history: np.ndarray, candidates: np.ndarray, position: np.ndarray | int | None = 0
) -> np.ndarray:
    """Feature rows for every (request, candidate), float32 [B * M, C + D], request-major.

    history     [B, H] item ids, oldest first, -1 padded on the left (or [H] for one request)
    candidates  [B, M] item ids (or [M])
    position    the slot each candidate is (or would be) shown in: an int for all, an array that
                broadcasts to [B, M], or None for "unknown". Training rows carry the logged slot. To
                rank candidates, score them all at one fixed slot so the position cancels out.

    Columns follow STORE_CATEGORICAL then STORE_DENSE.
    """
    history = np.atleast_2d(np.asarray(history, dtype=np.int64))
    cand = np.atleast_2d(np.asarray(candidates, dtype=np.int64))
    if len(history) != len(cand):
        raise ValueError(f"{len(history)} histories for {len(cand)} candidate lists")
    b, m = cand.shape
    valid = history >= 0
    safe = np.where(valid, history, 0)
    n_hist = valid.sum(axis=1)
    length = np.maximum(n_hist, 1)[:, None]
    new = n_hist == 0

    l1_hist = np.where(valid, items.cat_l1[safe], -1)
    leaf_hist = np.where(valid, items.cat[safe], -1)
    l1, leaf = items.cat_l1[cand], items.cat[cand]
    cat_share = (l1[:, :, None] == l1_hist[:, None, :]).sum(axis=2) / length
    shelf_share = (leaf[:, :, None] == leaf_hist[:, None, :]).sum(axis=2) / length
    last = history[:, -1] if history.shape[1] else np.full(b, -1, dtype=np.int64)
    has_last = last >= 0
    last_safe = np.where(has_last, last, 0)
    last_l1 = (l1 == items.cat_l1[last_safe][:, None]) & has_last[:, None]
    last_leaf = (leaf == items.cat[last_safe][:, None]) & has_last[:, None]

    log_price = items.log_price[cand].astype(np.float64)
    ref = (items.log_price[safe] * valid).sum(axis=1) / length[:, 0]
    gap = np.where(new[:, None], 0.0, log_price - ref[:, None])
    gap_last = np.where(has_last[:, None], log_price - items.log_price[last_safe][:, None], 0.0)

    if position is None:
        pos_code = np.zeros((b, m), dtype=np.int64)
    else:
        pos = np.broadcast_to(np.asarray(position, dtype=np.int64), (b, m))
        pos_code = np.where((pos >= 0) & (pos < MAX_POSITION), pos + 1, 0)
    band = np.searchsorted(items.price_edges, items.log_price[cand], side="right")
    bucket = np.broadcast_to(np.searchsorted(HISTORY_BUCKETS, n_hist, side="left")[:, None], (b, m))
    horizon = max(history.shape[1], 1)
    columns = [
        l1 + 1,
        leaf + 1,
        pos_code,
        band,
        bucket,
        items.log_pop[cand],
        items.rating[cand],
        log_price,
        cat_share,
        shelf_share,
        last_l1,
        last_leaf,
        gap,
        np.abs(gap),
        gap_last,
        np.broadcast_to((n_hist / horizon)[:, None], (b, m)),
        np.broadcast_to(new[:, None], (b, m)),
    ]
    return np.stack([np.asarray(c, dtype=np.float32) for c in columns], axis=2).reshape(b * m, len(columns))


def store_spec(items: StoreItems, source: str, simulated: bool, meta: dict[str, Any] | None = None):
    return FeatureSpec(
        source=source,
        simulated=simulated,
        tasks=STORE_TASKS,
        entry="impression",
        cat_names=STORE_CATEGORICAL,
        cardinalities=items.cardinalities,
        dense_names=STORE_DENSE,
        meta=dict(meta or {}),
    )


# --------------------------------------------------------------------------------------
# the scorer
# --------------------------------------------------------------------------------------


def _session(model_bytes: bytes, threads: int = 2):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    return ort.InferenceSession(model_bytes, sess_options=opts, providers=["CPUExecutionProvider"])


class MultiTaskScorer:
    """The exported ranker. `predict` returns one probability per funnel stage for every feature row."""

    name = "multitask"
    family = "ranker"

    def __init__(
        self, spec: FeatureSpec, model_bytes: bytes, items: StoreItems | None = None, threads: int = 2
    ) -> None:
        self.spec = spec
        self.items = items
        self._bytes = model_bytes
        self._threads = threads
        self._sess: Any = None
        self._top = np.asarray(spec.cardinalities, dtype=np.float32) - 1.0

    @property
    def simulated(self) -> bool:
        """True when the model was trained on simulated logs. Show it wherever its scores are shown."""
        return self.spec.simulated

    @property
    def tasks(self) -> tuple[str, ...]:
        return self.spec.tasks

    @classmethod
    def load(cls, path: Path, threads: int = 2) -> MultiTaskScorer:
        path = Path(path)
        spec = FeatureSpec.load(path / "spec.json")
        items = StoreItems.load(path / "items.npz") if (path / "items.npz").is_file() else None
        return cls(spec, (path / "model.onnx").read_bytes(), items, threads)

    def _run(self, x: np.ndarray) -> np.ndarray:
        if self._sess is None:
            self._sess = _session(self._bytes, self._threads)
        x = np.array(x, dtype=np.float32, copy=True, ndmin=2)
        if x.shape[1] != self.spec.width:
            raise ValueError(f"feature rows have {x.shape[1]} columns; the model expects {self.spec.width}")
        if len(x) == 0:
            return np.zeros((0, 2 * len(self.tasks)), dtype=np.float32)
        c = self.spec.n_cat
        # a code outside the vocabulary becomes 0 ("unknown"), never an out-of-range lookup
        codes = np.rint(np.nan_to_num(x[:, :c], nan=0.0))
        x[:, :c] = np.where((codes < 0) | (codes > self._top), 0.0, codes)
        x[:, c:] = np.nan_to_num(x[:, c:], nan=0.0, posinf=0.0, neginf=0.0)
        return self._sess.run([ONNX_OUTPUT], {ONNX_INPUT: x})[0]

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Probability of each stage over the entry space, [n, T], columns in the order of `tasks`."""
        return self._run(x)[:, : len(self.tasks)]

    def predict_conditional(self, x: np.ndarray) -> np.ndarray:
        """Each tower's own output, [n, T]: P(stage k | stage k - 1). Outside the rows where the
        earlier stage happened this is an extrapolation; the model was fitted to the products."""
        return self._run(x)[:, len(self.tasks) :]

    def score_candidates(
        self, history: np.ndarray, candidates: np.ndarray, position: int | None = 0
    ) -> dict[str, np.ndarray]:
        """Stage probabilities for the candidates of one request, each [M]. Store models only."""
        if self.items is None:
            raise RuntimeError("this model has no item table; build the feature rows and call predict()")
        candidates = np.asarray(candidates, dtype=np.int64).ravel()
        probs = self.predict(store_features(self.items, np.asarray(history).ravel(), candidates, position))
        return {task: probs[:, k] for k, task in enumerate(self.tasks)}
