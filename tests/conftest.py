"""Shared fixtures.

`tiny_ds` is the synthetic dataset of `reco.data.synthetic`: users belong to taste groups, each
group prefers one block of items, and items inside a block come in complementary pairs that are
bought in the same basket. A correct recommender must recover both signals, so tests can assert
behaviour and not just shapes.
"""

from __future__ import annotations

import os
import re

import pytest

# Tests fit toy models; none of that may reach the experiment tracker of the real project.
os.environ["RECO_TRACKING"] = "0"

from reco.data.store import Dataset
from reco.data.synthetic import make_catalog_frames, make_dataset

_TRAIN_MODULE = re.compile(r"^pytestmark\s*=.*\bpytest\.mark\.train\b", re.MULTILINE)


def pytest_ignore_collect(collection_path, config):
    """Do not import a test file marked `train` as a whole when the `-m` expression leaves every one
    of its tests out. Such a file imports torch at the top, and on this machine the CUDA build of
    torch commits about 4 GB just by being imported (CLAUDE.md, machine constraints), which a
    `-m "not train"` run would otherwise pay for tests it then deselects."""
    expression = config.option.markexpr
    if not expression or collection_path.suffix != ".py" or not collection_path.name.startswith("test_"):
        return None
    try:
        from _pytest.mark.expression import Expression

        compiled = Expression.compile(expression)
        # whatever other marks a test of the file carries: none of them, or all of them
        selected = any(
            compiled.evaluate(lambda name, marks=marks, **_: name in marks)
            for marks in ({"train"}, {"train", "slow", "db"})
        )
        if selected or not _TRAIN_MODULE.search(collection_path.read_text(encoding="utf-8")):
            return None
    except Exception:
        return None  # when in doubt, collect
    return True


@pytest.fixture(scope="session")
def tiny_ds() -> Dataset:
    return make_dataset()


# --------------------------------------------------------------------------------------
# serving fixtures: a catalog and an engine over the same synthetic dataset
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="session")
def tiny_frames(tiny_ds):
    return make_catalog_frames(tiny_ds)


@pytest.fixture(scope="session")
def tiny_catalog(tiny_frames):
    from reco.serving.catalog import Catalog

    items, cats = tiny_frames
    return Catalog.from_frames(items, cats, "synthetic")


@pytest.fixture(scope="session")
def tiny_models(tiny_ds, tmp_path_factory):
    """The classical models that need no training extras, fitted the way the final run fits them."""
    from reco.data.store import VAL
    from reco.eval.zoo import ZOO
    from reco.serving.engine import ModelStore

    store = ModelStore(root=tmp_path_factory.mktemp("models"))
    for name in (
        "random",
        "popular",
        "trending",
        "category_popular",
        "category_affinity",
        "copurchase",
        "itemknn",
        "rp3beta",
        "ease",
    ):
        entry = ZOO[name]
        model = entry.cls(**entry.defaults)
        model.name = name
        store.put(name, model.fit(tiny_ds, upto=VAL))
    return store


@pytest.fixture(scope="session")
def tiny_engine(tiny_catalog, tiny_models):
    from reco.serving.engine import Engine
    from reco.serving.policy import load_policies

    return Engine(tiny_catalog, load_policies(), tiny_models)
