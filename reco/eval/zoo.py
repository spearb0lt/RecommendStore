"""The model zoo: every model's default parameters and its hyperparameter search space.

All models get the same tuning budget (number of trials) on the validation period. Tuned values
are written to configs/models/<name>.yaml and picked up automatically from then on.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import yaml

from reco import config
from reco.models import (
    ALS,
    EASE,
    CategoryAffinity,
    CategoryPopular,
    Complement,
    CoPurchase,
    ItemKNN,
    MostPopular,
    RandomRecommender,
    RP3beta,
    Trending,
)
from reco.models.base import Recommender

Sampler = Callable[[np.random.Generator], Any]


def _log_uniform(lo: float, hi: float) -> Sampler:
    return lambda rng: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _uniform(lo: float, hi: float) -> Sampler:
    return lambda rng: float(rng.uniform(lo, hi))


def _choice(*options: Any) -> Sampler:
    return lambda rng: options[int(rng.integers(0, len(options)))]


@dataclass
class ZooEntry:
    name: str
    cls: type[Recommender]
    defaults: dict[str, Any] = field(default_factory=dict)
    space: dict[str, Sampler] = field(default_factory=dict)
    description: str = ""
    paper: str = ""

    def build(self, overrides: dict[str, Any] | None = None) -> Recommender:
        params = {**self.defaults, **tuned_params(self.name), **(overrides or {})}
        model = self.cls(**params)
        model.name = self.name
        return model


def tuned_params(name: str) -> dict[str, Any]:
    path = config.CONFIGS / "models" / f"{name}.yaml"
    if not path.exists():
        return {}
    doc = yaml.safe_load(path.read_text()) or {}
    return dict(doc.get("params", {}))


ZOO: dict[str, ZooEntry] = {
    e.name: e
    for e in (
        ZooEntry(
            "random",
            RandomRecommender,
            description="Uniform random ranking. The floor, and the off-policy reference.",
        ),
        ZooEntry(
            "popular",
            MostPopular,
            description="Most interactions in the training period.",
            paper="Ji et al., SIGIR 2020",
        ),
        ZooEntry(
            "trending",
            Trending,
            {"half_life_days": 30.0},
            {"half_life_days": _log_uniform(3, 365)},
            description="Time-decayed popularity.",
            paper="Ji et al., SIGIR 2020",
        ),
        ZooEntry(
            "category_popular",
            CategoryPopular,
            {"level": "l1", "global_mix": 0.1},
            {"level": _choice("l1", "dept"), "global_mix": _uniform(0.0, 0.5)},
            description="Popularity inside the categories the user already buys from.",
        ),
        ZooEntry(
            "category_affinity",
            CategoryAffinity,
            {"dept_weight": 0.3, "recency_decay": 0.9},
            {"dept_weight": _uniform(0.0, 1.0), "recency_decay": _uniform(0.6, 1.0)},
            description="Category match with the history, ignoring popularity. Ranks cold-start items.",
        ),
        ZooEntry(
            "copurchase",
            CoPurchase,
            {"unit": "basket", "min_support": 3, "alpha": 0.5, "topk": 50},
            {
                "min_support": _choice(2, 3, 5, 8),
                "alpha": _uniform(0.0, 1.0),
                "unit": _choice("basket", "user"),
                "recency_decay": _uniform(0.6, 1.0),
            },
            description="Same-basket lift / PMI. Complements.",
            paper="Linden et al., 2003",
        ),
        ZooEntry(
            "complement",
            Complement,
            {
                "min_support": 3,
                "alpha": 0.5,
                "dim": 64,
                "shift": 1.0,
                "blend": 0.6,
                "history": 0.5,
                "history_min_support": 5,
                "topk": 60,
            },
            {
                "min_support": _choice(2, 3, 5),
                "alpha": _uniform(0.0, 1.0),
                "dim": _choice(32, 64, 128),
                "shift": _choice(1.0, 2.0, 5.0),
                "blend": _uniform(0.3, 1.0),
                "history": _uniform(0.0, 1.0),
                "history_min_support": _choice(3, 5, 8),
                "recency_decay": _uniform(0.6, 1.0),
            },
            description="Basket and whole-history PMI blended with a basket-pair embedding; other product types only.",
            paper="McAuley et al., KDD 2015; Levy & Goldberg, NeurIPS 2014",
        ),
        ZooEntry(
            "itemknn",
            ItemKNN,
            {"shrink": 20.0, "weighting": "bm25", "topk": 100},
            {
                "shrink": _log_uniform(1, 500),
                "weighting": _choice("bm25", "tfidf", "none"),
                "topk": _choice(50, 100, 200),
                "recency_decay": _uniform(0.6, 1.0),
            },
            description="Cosine similarity between item interaction vectors.",
            paper="Sarwar et al., WWW 2001",
        ),
        ZooEntry(
            "rp3beta",
            RP3beta,
            {"alpha": 0.8, "beta": 0.4, "topk": 100},
            {
                "alpha": _uniform(0.3, 1.2),
                "beta": _uniform(0.0, 0.8),
                "topk": _choice(50, 100, 200),
                "recency_decay": _uniform(0.6, 1.0),
            },
            description="Random walk with a popularity penalty.",
            paper="Christoffel et al., RecSys 2015",
        ),
        ZooEntry(
            "ease",
            EASE,
            {"l2": 300.0, "n_head": 16000, "topk": 150},
            {
                "l2": _log_uniform(20, 3000),
                "topk": _choice(100, 150, 300),
                "recency_decay": _uniform(0.6, 1.0),
            },
            description="Closed-form linear item-item model on the head of the catalog.",
            paper="Steck, WWW 2019",
        ),
        ZooEntry(
            "als",
            ALS,
            {"factors": 96, "regularization": 0.05, "alpha": 20.0, "iterations": 20},
            {
                "factors": _choice(64, 96, 128),
                "regularization": _log_uniform(0.003, 1.0),
                "alpha": _log_uniform(2, 100),
                "iterations": _choice(15, 25),
            },
            description="Implicit matrix factorisation with exact fold-in of new histories.",
            paper="Hu et al., ICDM 2008; Rendle et al., 2021",
        ),
    )
}

CLASSICAL = (
    "random",
    "popular",
    "trending",
    "category_popular",
    "category_affinity",
    "copurchase",
    "itemknn",
    "rp3beta",
    "ease",
    "als",
)
