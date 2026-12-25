"""The demo store: the whole API over a small made-up catalog.

The real catalog is derived from a dataset that is not in the repository, so a clean clone has no
products and no trained models. Demo mode fills that gap: it generates the synthetic dataset of
`reco.data.synthetic` (planted taste groups and complementary pairs), fits the classical
recommenders on it in a few seconds, loads everything into a throwaway SQLite file, and serves the
same routes as the real store. It needs no dataset, no artifacts, no Postgres and no keys.

What it is not: a result. Every product, price, rating, review and shopper in it is generated, the
catalog has 240 items, and nothing measured on it says anything about the real models. The API
reports `dataset_version: "synthetic"` on `/healthz` and the storefront shows a notice.
"""

from __future__ import annotations

import dataclasses
import logging
import secrets
import tempfile
from pathlib import Path

import numpy as np
from fastapi import FastAPI

log = logging.getLogger("recoapi.demo")

# The recommenders that fit from interactions alone, with no training extras installed. Policies
# that need anything else (text embeddings, neural models, the learned ranker) report themselves as
# not loaded and their surfaces fall back, exactly as on a real deployment that lacks a model.
DEMO_MODELS = (
    "random",
    "popular",
    "trending",
    "category_popular",
    "category_affinity",
    "copurchase",
    "complement",
    "itemknn",
    "rp3beta",
    "ease",
)

DEMO_EXTRAS = 0.5

# One demo shopper per taste group: user u belongs to group u % 6.
_PERSONA_USERS = (0, 1, 2, 3, 4, 5)


def fit_demo_models(ds, root: Path):
    """Fit the demo recommenders the way the final run fits them (on TRAIN and VAL)."""
    from reco.data.store import VAL
    from reco.eval.zoo import ZOO
    from reco.serving.engine import ModelStore

    store = ModelStore(root=root)
    for name in DEMO_MODELS:
        entry = ZOO[name]
        model = entry.cls(**entry.defaults)
        model.name = name
        store.put(name, model.fit(ds, upto=VAL))
    return store


def create_demo_app(workdir: Path | None = None, database_url: str | None = None) -> FastAPI:
    """Build the demo app. `workdir` receives the SQLite file and fitted models; a temporary
    directory is used when it is not given. `database_url` points the demo at another database
    (the tests use this); by default it is a fresh SQLite file."""
    from reco.bandits.config import SelectorBook
    from reco.data.store import VAL
    from reco.data.synthetic import (
        SYNTHETIC_VERSION,
        demo_reviews,
        dress_for_demo,
        make_catalog_frames,
        make_dataset,
    )
    from reco.experiments.config import ExperimentBook
    from reco.ops.rollout import RolloutBook
    from reco.serving.catalog import Catalog
    from reco.serving.engine import Engine
    from reco.serving.policy import load_policies
    from recoapi.db import Base, make_engine, make_session_factory
    from recoapi.loader import load_catalog, load_reviews
    from recoapi.main import create_app
    from recoapi.settings import Settings
    from recoapi.state import PersonaData

    workdir = Path(workdir or tempfile.mkdtemp(prefix="recommendstore-demo-"))
    workdir.mkdir(parents=True, exist_ok=True)
    lab_dir = workdir / "lab"
    lab_dir.mkdir(exist_ok=True)

    # Half the baskets hold a third item, so a product has more than one companion: a bundle or a
    # "goes well with" rail then survives the exploration layer leaving one of them out.
    ds = make_dataset(extras=DEMO_EXTRAS)
    items, cats = dress_for_demo(*make_catalog_frames(ds))
    catalog = Catalog.from_frames(items, cats, SYNTHETIC_VERSION)
    # The catalog puts the two halves of a planted pair on sibling shelves (a speaker and its
    # charger are different product types); the generated dataset has them on one. The models are
    # fitted on the catalog's view, or the complement model, which never pairs two items of one
    # product type, would discard every planted pair.
    shelves = (ds.item_cat.astype(np.int32) * 2 + np.arange(ds.n_items) % 2).astype(ds.item_cat.dtype)
    prices = items["price"].to_numpy().astype(ds.item_price.dtype)  # the demo's prices, not the generator's
    ds = dataclasses.replace(ds, item_cat=shelves, item_price=prices)
    engine = Engine(catalog, load_policies(), fit_demo_models(ds, workdir / "models"))

    url = database_url or f"sqlite:///{(workdir / 'demo.db').as_posix()}"
    db_engine = make_engine(url)
    Base.metadata.drop_all(db_engine)
    Base.metadata.create_all(db_engine)
    factory = make_session_factory(db_engine)
    load_catalog(factory, frames=(items, cats))
    load_reviews(factory, frame=demo_reviews(ds))

    hist = ds.histories(VAL)
    depts = catalog.depts
    personas = {}
    for u in _PERSONA_USERS:
        history = hist.of(u).tolist()
        group = u % 6
        dept = depts[group % len(depts)]
        personas[u] = PersonaData(
            id=u,
            label=f"Demo shopper {u + 1}",
            description=f"A generated shopper from taste group {group + 1}, who mostly buys from one part of {dept}.",
            top_departments=[dept],
            n_interactions=len(history),
            history=history,
            sample_items=history[-3:],
        )

    settings = Settings(
        database_url=url,
        # a new signing key per start: demo sessions do not outlive the process, like the database
        session_secret=secrets.token_urlsafe(32),
        reco_profile="local",
        llm_mode="off",
    )
    log.info("demo store ready: %d items, %d shoppers, database %s", ds.n_items, ds.n_users, url)
    return create_app(
        settings=settings,
        catalog=catalog,
        engine=engine,
        session_factory=factory,
        # Empty books: the experiments, bandits and rollouts configured for the real store name
        # policies and surfaces of the real catalog and have no meaning here.
        state_overrides={
            "personas": personas,
            "lab_dir": lab_dir,
            "extras": {"experiments": ExperimentBook(), "bandits": SelectorBook(), "rollout": RolloutBook()},
        },
    )
