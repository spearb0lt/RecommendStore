"""Shared fixtures.

`tiny_ds` is a synthetic dataset with planted structure: users belong to taste groups, each group
prefers one block of items, and items inside a block come in complementary pairs that are bought in
the same basket. A correct recommender must recover both signals, so tests can assert behaviour and
not just shapes.
"""

from __future__ import annotations

import numpy as np
import pytest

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
