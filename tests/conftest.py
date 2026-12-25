"""Shared fixtures.

`tiny_ds` is a synthetic dataset with planted structure: users belong to taste groups, each group
prefers one block of items, and items inside a block come in complementary pairs that are bought in
the same basket. A correct recommender must recover both signals, so tests can assert behaviour and
not just shapes.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

# Tests fit toy models; none of that may reach the experiment tracker of the real project.
os.environ["RECO_TRACKING"] = "0"

from reco.data.store import Dataset


def make_dataset(
    n_users: int = 600,
    n_groups: int = 6,
    items_per_group: int = 40,
    events_per_user: int = 24,
    noise: float = 0.1,
    seed: int = 0,
) -> Dataset:
    rng = np.random.default_rng(seed)
    n_items = n_groups * items_per_group
    day = 86_400_000
    t0 = 1_600_000_000_000
    users, items, ts = [], [], []
    for u in range(n_users):
        g = u % n_groups
        start = int(rng.integers(0, 300))  # day offset
        for e in range(events_per_user // 2):
            if rng.random() < noise:
                base = int(rng.integers(0, n_items // 2)) * 2
            else:
                # popularity inside a group is skewed toward low item indices
                within = min(int(rng.exponential(items_per_group / 8)), items_per_group // 2 - 1) * 2
                base = g * items_per_group + within
            t = t0 + (start + e * 5) * day + int(rng.integers(0, day // 2))
            # complementary pair (base, base + 1) bought on the same day
            users += [u, u]
            items += [base, base + 1]
            ts += [t, t + 60_000]
    user = np.array(users, dtype=np.int32)
    item = np.array(items, dtype=np.int32)
    tsa = np.array(ts, dtype=np.int64)
    # drop duplicate (user, item) pairs, keep the earliest
    order = np.lexsort((tsa, item, user))
    user, item, tsa = user[order], item[order], tsa[order]
    keep = np.ones(len(user), dtype=bool)
    keep[1:] = (user[1:] != user[:-1]) | (item[1:] != item[:-1])
    user, item, tsa = user[keep], item[keep], tsa[keep]
    order = np.lexsort((item, user, tsa))
    user, item, tsa = user[order], item[order], tsa[order]

    t_val = int(np.quantile(tsa, 0.8)) // day * day
    t_test = int(np.quantile(tsa, 0.9)) // day * day
    split = np.where(tsa < t_val, 0, np.where(tsa < t_test, 1, 2)).astype(np.int8)
    _, basket = np.unique(np.stack([user, tsa // day]), axis=1, return_inverse=True)

    group_of_item = np.arange(n_items) // items_per_group
    return Dataset(
        n_users=n_users,
        n_items=n_items,
        user=user,
        item=item,
        ts=tsa,
        rating=np.full(len(user), 5.0, dtype=np.float32),
        split=split,
        basket=basket.astype(np.int32).ravel(),
        item_dept=(group_of_item % 3).astype(np.int16),
        item_cat=(np.arange(n_items) // 8).astype(np.int32),
        item_cat_l1=group_of_item.astype(np.int32),
        item_price=(5.0 + (np.arange(n_items) % 17) * 3.0).astype(np.float32),
        depts=["a", "b", "c"],
        t_val=t_val,
        t_test=t_test,
        version="synthetic",
    )


@pytest.fixture(scope="session")
def tiny_ds() -> Dataset:
    return make_dataset()


# --------------------------------------------------------------------------------------
# serving fixtures: a catalog and an engine over the same synthetic dataset
# --------------------------------------------------------------------------------------

ADJECTIVES = ["compact", "wireless", "ceramic", "folding", "stainless", "organic", "ergonomic", "vintage"]
NOUNS = [
    "speaker",
    "kettle",
    "lamp",
    "backpack",
    "notebook",
    "blender",
    "keyboard",
    "puzzle",
    "bottle",
    "charger",
]
BRANDS = ["Acme", "Borealis", "Cobalt", "Dune", "Ember", "Fjord"]


def make_catalog_frames(ds: Dataset):
    """Item and category tables shaped like data/processed, for the synthetic dataset."""
    import polars as pl

    from reco.data.store import TRAIN

    n = ds.n_items
    depts = ["electronics", "home", "toys"]
    # 4 items per leaf: the two halves of a planted pair (2n, 2n+1) sit on sibling shelves, the way a
    # phone and its case do, so complements come from another leaf of the same level-1 category
    leaf = ds.item_cat.astype(int) * 2 + (np.arange(n) % 2)
    l1 = ds.item_cat_l1.astype(int)  # 40 items per level-1 category
    dept = ds.item_dept.astype(int)
    cats = [
        {"category_id": d, "parent_id": None, "level": 0, "name": depts[d].title(), "dept": depts[d]}
        for d in range(3)
    ]
    for g in sorted(set(l1.tolist())):
        d = int(dept[np.flatnonzero(l1 == g)[0]])
        cats.append(
            {"category_id": 10 + g, "parent_id": d, "level": 1, "name": f"Group {g}", "dept": depts[d]}
        )
    for c in sorted(set(leaf.tolist())):
        g = int(l1[np.flatnonzero(leaf == c)[0]])
        d = int(dept[np.flatnonzero(leaf == c)[0]])
        cats.append(
            {"category_id": 100 + c, "parent_id": 10 + g, "level": 2, "name": f"Shelf {c}", "dept": depts[d]}
        )
    by_id = {c["category_id"]: c for c in cats}
    for c in cats:
        names, cur = [], c
        while cur is not None:
            names.append(cur["name"])
            cur = by_id.get(cur["parent_id"])
        c["path"] = " > ".join(reversed(names))
    counts = ds.item_counts(TRAIN)
    rows = []
    for i in range(n):
        title = f"{BRANDS[i % 6]} {ADJECTIVES[i % 8]} {NOUNS[(i // 2) % 10]} model {i}"
        rows.append(
            {
                "item_idx": i,
                "parent_asin": f"B{i:09d}",
                "dept": depts[int(dept[i])],
                "title": title,
                "brand": BRANDS[i % 6],
                "price": float(ds.item_price[i]),
                "category_id": 100 + int(leaf[i]),
                "category_l1_id": 10 + int(l1[i]),
                "category_path": [
                    depts[int(dept[i])].title(),
                    f"Group {int(l1[i])}",
                    f"Shelf {int(leaf[i])}",
                ],
                "image_large": f"https://img.example/{i}.jpg",
                "image_hires": f"https://img.example/{i}_hd.jpg",
                "images_json": f'[{{"large":"https://img.example/{i}.jpg","hires":"https://img.example/{i}_hd.jpg"}}]',
                "features": [f"Feature one of item {i}", "Feature two"],
                "description": f"Description of item {i}.",
                "details_json": '{"Material":"Steel"}',
                "rating_avg": 3.0 + (i % 5) * 0.5,
                "rating_count": 10 + i,
                "r1": 1,
                "r2": 1,
                "r3": 2,
                "r4": 3,
                "r5": 3 + i,
                "n_train": int(counts[i]),
                "first_ts": 1_600_000_000_000 + i * 86_400_000,
            }
        )
    items = pl.DataFrame(
        rows, schema_overrides={"item_idx": pl.Int32, "category_id": pl.Int32, "category_l1_id": pl.Int32}
    )
    cats_df = pl.DataFrame(
        cats, schema_overrides={"category_id": pl.Int32, "parent_id": pl.Int32, "level": pl.Int8}
    )
    return items, cats_df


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
