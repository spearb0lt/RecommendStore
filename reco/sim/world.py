"""The simulated world: latent item factors and a population of shoppers. SIMULATED DATA.

What is fitted from the real data (Amazon Reviews 2023 slice, all periods)
    item factors      truncated SVD of the user x item matrix after a popularity correction (each
                      interaction is divided by sqrt(user activity) and by item popularity to the
                      power `pop_alpha`), then shrunk towards the mean vector of the item's leaf
                      category with pseudo-count `cat_shrink`. The category part is the content
                      half of the hybrid: an item with few interactions sits near its shelf.
    item quality      mean star rating, shrunk to the global mean, standardised.
    prices, categories, popularity   taken from the catalog as they are.
    shoppers          a sample of real histories. A shopper's taste vector is the mean factor of the
                      items in the history; the reference price is the mean log price of the history;
                      category affinity is the share of the history in each level-1 category.

What is assumed (not estimated from anything; change it in `WorldConfig`)
    pop_alpha         the popularity-correction exponent. The plan's reference for debiasing is Huang
                      et al. (RecSys 2020); what is implemented is the simpler power-law correction,
                      and the exponent is a choice, not an estimate.
    taste_noise       how much of a shopper's taste is not explained by the history.
    cold_share        the share of synthetic new visitors (no history; taste drawn around a random
                      category centre).
    price sensitivity and patience distributions.

Why this is a different model from the served ones. The served zoo holds neighbourhood models, EASE
and implicit ALS, all fitted on the training period. This model is a popularity-corrected spectral
factorisation with category shrinkage, fitted on every period. A policy never reads `item_vec` or a
shopper's `vec`; it sees `World.public` (popularity, price, categories, rating) and the history.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from reco import config

WORLD_DIR = config.ARTIFACTS / "sim"


@dataclass(frozen=True)
class WorldConfig:
    dim: int = 32
    pop_alpha: float = 0.5
    cat_shrink: float = 5.0
    rating_shrink: float = 10.0
    max_fit_users: int = 400_000
    n_histories: int = 60_000
    history_len: int = 20
    taste_noise: float = 0.35
    price_sens_sigma: float = 0.5
    patience_mean: float = 6.0


@dataclass(frozen=True)
class PublicItems:
    """What a policy is allowed to know about the catalog."""

    pop: np.ndarray  # interactions observed before the test period
    price: np.ndarray
    cat: np.ndarray  # leaf category, re-indexed from 0
    cat_l1: np.ndarray  # level-1 category, re-indexed from 0
    rating: np.ndarray  # standardised shrunk mean rating
    n_l1: int

    @property
    def n_items(self) -> int:
        return len(self.pop)


@dataclass
class Users:
    """A batch of simulated shoppers. `vec`, `cat_aff`, `price_sens` and `patience` are latent."""

    vec: np.ndarray  # [B, d]
    cat_aff: np.ndarray  # [B, n_l1]
    ref_logprice: np.ndarray  # [B]
    price_sens: np.ndarray  # [B]
    patience: np.ndarray  # [B]
    history: np.ndarray  # [B, H] item ids, oldest first, -1 padded on the left
    hist_len: np.ndarray  # [B]
    cold: np.ndarray  # [B] bool

    def __len__(self) -> int:
        return len(self.vec)


def _unit(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, 1e-12)


@dataclass
class World:
    item_vec: np.ndarray  # [N, d] unit vectors (latent)
    item_quality: np.ndarray  # [N] standardised (public as `rating`)
    item_price: np.ndarray  # [N] dollars
    item_cat: np.ndarray  # [N] leaf category, 0-based
    item_cat_l1: np.ndarray  # [N] level-1 category, 0-based
    item_pop: np.ndarray  # [N] interactions before the test period
    l1_centroid: np.ndarray  # [n_l1, d]
    hist_items: np.ndarray  # [U, H] real histories, -1 padded on the left
    cfg: WorldConfig = field(default_factory=WorldConfig)
    meta: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ basic views
    @property
    def n_items(self) -> int:
        return len(self.item_vec)

    @property
    def n_l1(self) -> int:
        return len(self.l1_centroid)

    @property
    def public(self) -> PublicItems:
        return PublicItems(
            pop=self.item_pop,
            price=self.item_price,
            cat=self.item_cat,
            cat_l1=self.item_cat_l1,
            rating=self.item_quality,
            n_l1=self.n_l1,
        )

    @property
    def log_price(self) -> np.ndarray:
        return np.log(np.maximum(self.item_price, 0.01))

    # ------------------------------------------------------------------ fitting
    @classmethod
    def fit(cls, ds, cfg: WorldConfig | None = None, seed: int = 0) -> World:
        """Fit the world on a `reco.data.store.Dataset` (all periods)."""
        from scipy.sparse.linalg import svds

        from reco.data.store import TEST, VAL

        cfg = cfg or WorldConfig()
        rng = np.random.default_rng(seed)
        n_items = ds.n_items
        mat = ds.matrix(TEST)
        if ds.n_users > cfg.max_fit_users:
            mat = mat[np.sort(rng.choice(ds.n_users, cfg.max_fit_users, replace=False))]
        counts = np.asarray(mat.sum(axis=0)).ravel()
        activity = np.asarray(mat.sum(axis=1)).ravel()
        scaled = (
            sp.diags(1.0 / np.sqrt(np.maximum(activity, 1.0)))
            @ mat
            @ sp.diags(np.power(counts + 1.0, -cfg.pop_alpha))
        ).astype(np.float32)
        dim = int(min(cfg.dim, min(scaled.shape) - 1))
        _, s, vt = svds(scaled, k=dim, random_state=seed)
        vec = (vt.T * np.sqrt(s)[None, :]).astype(np.float64)

        _, cat = np.unique(ds.item_cat, return_inverse=True)
        _, cat_l1 = np.unique(ds.item_cat_l1, return_inverse=True)
        n_l1 = int(cat_l1.max()) + 1

        def centroid(codes: np.ndarray, size: int) -> np.ndarray:
            sums = np.zeros((size, dim))
            np.add.at(sums, codes, vec * counts[:, None])
            weight = np.bincount(codes, weights=counts, minlength=size)
            return sums / np.maximum(weight, 1.0)[:, None]

        l1_centroid = centroid(cat_l1, n_l1)
        leaf_centroid = centroid(cat, int(cat.max()) + 1)
        empty_leaf = np.linalg.norm(leaf_centroid, axis=1) < 1e-12
        if empty_leaf.any():
            first_item = np.zeros(len(leaf_centroid), dtype=np.int64)
            first_item[cat[::-1]] = np.arange(n_items)[::-1]
            leaf_centroid[empty_leaf] = l1_centroid[cat_l1[first_item[empty_leaf]]]
        vec = (counts[:, None] * vec + cfg.cat_shrink * leaf_centroid[cat]) / (counts + cfg.cat_shrink)[
            :, None
        ]
        dead = np.linalg.norm(vec, axis=1) < 1e-12
        vec[dead] = rng.normal(size=(int(dead.sum()), dim))
        vec = _unit(vec)

        rating_sum = np.bincount(ds.item, weights=ds.rating.astype(np.float64), minlength=n_items)
        rating_n = np.bincount(ds.item, minlength=n_items)
        global_mean = float(ds.rating.mean())
        rating = (rating_sum + cfg.rating_shrink * global_mean) / (rating_n + cfg.rating_shrink)
        quality = (rating - rating.mean()) / max(float(rating.std()), 1e-9)

        price = ds.item_price.astype(np.float64).copy()
        bad = ~np.isfinite(price) | (price <= 0)
        if bad.any():
            price[bad] = float(np.nanmedian(price[~bad])) if (~bad).any() else 20.0

        hist = ds.histories(TEST)
        lengths = hist.lengths()
        eligible = np.flatnonzero(lengths >= 1)
        take = rng.choice(eligible, min(cfg.n_histories, len(eligible)), replace=False)
        h = cfg.history_len
        hist_items = np.full((len(take), h), -1, dtype=np.int32)
        for row, u in enumerate(take):
            tail = hist.of(int(u))[-h:]
            hist_items[row, h - len(tail) :] = tail

        return cls(
            item_vec=vec.astype(np.float32),
            item_quality=quality.astype(np.float32),
            item_price=price.astype(np.float32),
            item_cat=cat.astype(np.int32),
            item_cat_l1=cat_l1.astype(np.int32),
            item_pop=ds.item_counts(VAL).astype(np.float32),
            l1_centroid=_unit(l1_centroid).astype(np.float32),
            hist_items=hist_items,
            cfg=cfg,
            meta={
                "simulated": True,
                "source": "fitted",
                "dataset_version": ds.version,
                "seed": seed,
                "fit_users": int(mat.shape[0]),
                "fit_interactions": int(mat.nnz),
                "singular_values": [round(float(x), 4) for x in s[::-1][:8]],
                "histories": len(take),
                "imputed_prices": int(bad.sum()),
            },
        )

    @classmethod
    def synthetic(
        cls,
        n_items: int = 400,
        dim: int = 8,
        n_l1: int = 8,
        leaves_per_l1: int = 5,
        n_histories: int = 2000,
        seed: int = 0,
        cfg: WorldConfig | None = None,
    ) -> World:
        """A small world with planted structure, for tests and for runs without the dataset."""
        cfg = cfg or WorldConfig(dim=dim, history_len=12)
        rng = np.random.default_rng(seed)
        cat_l1 = np.arange(n_items) % n_l1
        cat = cat_l1 * leaves_per_l1 + (np.arange(n_items) // n_l1) % leaves_per_l1
        centre = _unit(rng.normal(size=(n_l1, dim)))
        vec = _unit(centre[cat_l1] + 0.55 * rng.normal(size=(n_items, dim)))
        pop = np.floor(rng.pareto(1.2, n_items) * 20.0) + 1.0
        price = np.exp(rng.normal(3.0, 0.8, n_items))
        h = cfg.history_len
        hist_items = np.full((n_histories, h), -1, dtype=np.int32)
        by_l1 = [np.flatnonzero(cat_l1 == g) for g in range(n_l1)]
        for u in range(n_histories):
            length = int(rng.integers(3, h + 1))
            home = int(rng.integers(n_l1))
            picks = [
                int(rng.choice(by_l1[home])) if rng.random() < 0.8 else int(rng.integers(n_items))
                for _ in range(length)
            ]
            hist_items[u, h - length :] = picks
        return cls(
            item_vec=vec.astype(np.float32),
            item_quality=rng.normal(size=n_items).astype(np.float32),
            item_price=price.astype(np.float32),
            item_cat=cat.astype(np.int32),
            item_cat_l1=cat_l1.astype(np.int32),
            item_pop=pop.astype(np.float32),
            l1_centroid=centre.astype(np.float32),
            hist_items=hist_items,
            cfg=cfg,
            meta={"simulated": True, "source": "synthetic", "dataset_version": "synthetic", "seed": seed},
        )

    # ------------------------------------------------------------------ persistence (artifacts/, never git)
    def save(self, path: Path) -> Path:
        import json

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            item_vec=self.item_vec,
            item_quality=self.item_quality,
            item_price=self.item_price,
            item_cat=self.item_cat,
            item_cat_l1=self.item_cat_l1,
            item_pop=self.item_pop,
            l1_centroid=self.l1_centroid,
            hist_items=self.hist_items,
            cfg=np.array(json.dumps(asdict(self.cfg))),
            meta=np.array(json.dumps(self.meta)),
        )
        return path

    @classmethod
    def load(cls, path: Path) -> World:
        import json

        with np.load(Path(path), allow_pickle=False) as z:
            return cls(
                item_vec=z["item_vec"],
                item_quality=z["item_quality"],
                item_price=z["item_price"],
                item_cat=z["item_cat"],
                item_cat_l1=z["item_cat_l1"],
                item_pop=z["item_pop"],
                l1_centroid=z["l1_centroid"],
                hist_items=z["hist_items"],
                cfg=WorldConfig(**json.loads(str(z["cfg"]))),
                meta=json.loads(str(z["meta"])),
            )

    # ------------------------------------------------------------------ shoppers
    def sample_users(
        self, n: int, rng: np.random.Generator, cold_share: float = 0.1, taste_noise: float | None = None
    ) -> Users:
        """Draw shoppers: real histories with a taste vector inferred from them, plus cold visitors."""
        cfg = self.cfg
        noise = cfg.taste_noise if taste_noise is None else taste_noise
        dim = self.item_vec.shape[1]
        history = self.hist_items[rng.integers(0, len(self.hist_items), n)].copy()
        cold = rng.random(n) < cold_share
        history[cold] = -1
        valid = history >= 0
        hist_len = valid.sum(axis=1)
        safe = np.where(valid, history, 0)

        vec = (self.item_vec[safe] * valid[..., None]).sum(axis=1) / np.maximum(hist_len, 1)[:, None]
        l1_weight = np.bincount(self.item_cat_l1, weights=self.item_pop + 1.0, minlength=self.n_l1)
        home = rng.choice(self.n_l1, size=n, p=l1_weight / l1_weight.sum())
        vec[cold] = self.l1_centroid[home[cold]]
        vec = _unit(_unit(vec) + noise * rng.normal(size=(n, dim)) / np.sqrt(dim))

        cat_aff = np.zeros((n, self.n_l1), dtype=np.float32)
        rows = np.broadcast_to(np.arange(n)[:, None], history.shape)
        np.add.at(cat_aff, (rows[valid], self.item_cat_l1[history[valid]]), 1.0)
        cat_aff /= np.maximum(hist_len, 1)[:, None]
        cat_aff[cold, home[cold]] = 1.0

        log_price = self.log_price
        ref = (log_price[safe] * valid).sum(axis=1) / np.maximum(hist_len, 1)
        ref[cold] = float(np.median(log_price))
        return Users(
            vec=vec.astype(np.float32),
            cat_aff=cat_aff,
            ref_logprice=ref.astype(np.float32),
            price_sens=rng.lognormal(0.0, cfg.price_sens_sigma, n).astype(np.float32),
            patience=(2.0 + rng.exponential(max(cfg.patience_mean - 2.0, 0.1), n)).astype(np.float32),
            history=history,
            hist_len=hist_len.astype(np.int32),
            cold=cold,
        )


def load_or_fit_world(seed: int = 0, cfg: WorldConfig | None = None, refit: bool = False) -> World:
    """The world for the real catalog, cached under artifacts/sim/ (gitignored)."""
    import json

    manifest = json.loads((config.PROCESSED / "manifest.json").read_text())
    path = WORLD_DIR / f"world_{manifest['dataset_version']}_seed{seed}.npz"
    if path.is_file() and not refit and cfg is None:
        return World.load(path)
    from reco.data.store import Dataset

    world = World.fit(Dataset.load(), cfg, seed)
    world.save(path)
    return world
