"""Serving-side recommenders and the registry that maps a saved model back to its class."""

from __future__ import annotations

import json
from pathlib import Path

from reco.models.base import EmbeddingModel, HistoryBatch, ItemToItem, Recommender
from reco.models.latent import ALS, PooledEmbedding
from reco.models.neighbors import EASE, CoPurchase, ItemKNN, RP3beta
from reco.models.onnx_models import AutoencoderModel, SequenceEncoderModel
from reco.models.popularity import CategoryAffinity, CategoryPopular, MostPopular, RandomRecommender, Trending

CLASSES: dict[str, type[Recommender]] = {
    cls.__name__: cls
    for cls in (
        RandomRecommender,
        MostPopular,
        Trending,
        CategoryPopular,
        CategoryAffinity,
        CoPurchase,
        ItemKNN,
        RP3beta,
        EASE,
        ALS,
        PooledEmbedding,
        SequenceEncoderModel,
        AutoencoderModel,
        ItemToItem,
    )
}


class PrecomputedItemToItem(ItemToItem):
    """An item-to-item table computed elsewhere (for example nearest neighbours of text embeddings)."""

    name = "i2i"

    def __init__(self, label: str = "i2i", family: str = "item-item", **p) -> None:
        super().__init__(label=label, family=family, **p)
        self.name = label
        self.family = family

    def fit(self, ds, upto: int = 0):
        raise RuntimeError("PrecomputedItemToItem has no fit(); assign W directly")


CLASSES["PrecomputedItemToItem"] = PrecomputedItemToItem


def load_model(path: Path) -> Recommender:
    """Load any saved model by reading the class name from its model.json."""
    info = json.loads((Path(path) / "model.json").read_text())
    cls = CLASSES[info["class"]]
    return cls.load(Path(path))


__all__ = [
    "ALS",
    "CLASSES",
    "EASE",
    "AutoencoderModel",
    "CategoryAffinity",
    "CategoryPopular",
    "CoPurchase",
    "EmbeddingModel",
    "HistoryBatch",
    "ItemKNN",
    "ItemToItem",
    "MostPopular",
    "PooledEmbedding",
    "PrecomputedItemToItem",
    "RP3beta",
    "RandomRecommender",
    "Recommender",
    "SequenceEncoderModel",
    "Trending",
    "load_model",
]
