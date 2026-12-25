"""Serving-side recommenders and the registry that maps a saved model back to its class."""

from __future__ import annotations

import json
from pathlib import Path

from reco.models.base import EmbeddingModel, HistoryBatch, ItemToItem, Recommender
from reco.models.complement import Complement
from reco.models.latent import ALS, GraphPooled, PooledEmbedding
from reco.models.neighbors import EASE, CoPurchase, ItemKNN, RP3beta
from reco.models.onnx_models import AutoencoderModel, SequenceEncoderModel
from reco.models.popularity import CategoryAffinity, CategoryPopular, MostPopular, RandomRecommender, Trending
from reco.models.semantic import SemanticIDModel

CLASSES: dict[str, type[Recommender]] = {
    cls.__name__: cls
    for cls in (
        RandomRecommender,
        MostPopular,
        Trending,
        CategoryPopular,
        CategoryAffinity,
        CoPurchase,
        Complement,
        ItemKNN,
        RP3beta,
        EASE,
        ALS,
        PooledEmbedding,
        GraphPooled,
        SequenceEncoderModel,
        AutoencoderModel,
        SemanticIDModel,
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


# Classes that live outside this package (they build on it) are imported when first needed.
_ELSEWHERE = {"LTRRanker": "reco.rank.ltr", "MultiTaskRanker": "reco.rank.multitask_ranker"}


def load_model(path: Path) -> Recommender:
    """Load any saved model by reading the class name from its model.json."""
    info = json.loads((Path(path) / "model.json").read_text())
    name = info["class"]
    if name not in CLASSES and name in _ELSEWHERE:
        import importlib

        CLASSES[name] = getattr(importlib.import_module(_ELSEWHERE[name]), name)
    return CLASSES[name].load(Path(path))


__all__ = [
    "ALS",
    "CLASSES",
    "EASE",
    "AutoencoderModel",
    "CategoryAffinity",
    "CategoryPopular",
    "CoPurchase",
    "Complement",
    "EmbeddingModel",
    "GraphPooled",
    "HistoryBatch",
    "ItemKNN",
    "ItemToItem",
    "MostPopular",
    "PooledEmbedding",
    "PrecomputedItemToItem",
    "RP3beta",
    "RandomRecommender",
    "Recommender",
    "SemanticIDModel",
    "SequenceEncoderModel",
    "Trending",
    "load_model",
]
