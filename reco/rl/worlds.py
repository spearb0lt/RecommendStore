"""Worlds for the RL experiments. SIMULATED DATA.

The fitted world holds the whole catalog. Training a sequence model with a full softmax over it on a
CPU takes hours, so the laptop-scale runs use `subset_world`: the same fitted world restricted to its
most popular items, with prices, categories, quality and latent factors unchanged. Every result
states the catalog size it was measured on.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from reco.sim.world import World


def subset_world(world: World, n_items: int) -> World:
    """The world restricted to its `n_items` most popular items (ties broken by item id).

    Histories keep only the retained items and histories left empty are dropped. Category codes are
    re-indexed from 0. `meta["subset_item_ids"]` maps a new item index back to the original one.
    """
    if n_items >= world.n_items:
        return world
    keep = np.sort(np.argsort(-world.item_pop, kind="stable")[:n_items])
    new_id = np.full(world.n_items, -1, dtype=np.int64)
    new_id[keep] = np.arange(n_items)

    hist = world.hist_items
    mapped = np.where(hist >= 0, new_id[np.where(hist >= 0, hist, 0)], -1)
    h = hist.shape[1]
    out = np.full(mapped.shape, -1, dtype=np.int32)
    for row in range(len(mapped)):  # re-align to the right after dropping items
        kept = mapped[row][mapped[row] >= 0]
        if len(kept):
            out[row, h - len(kept) :] = kept
    out = out[(out >= 0).any(axis=1)]
    if len(out) == 0:
        raise ValueError("no history survives the restriction; keep more items")

    l1_codes, cat_l1 = np.unique(world.item_cat_l1[keep], return_inverse=True)
    _, cat = np.unique(world.item_cat[keep], return_inverse=True)
    meta = {
        **world.meta,
        "simulated": True,
        "subset_of_items": int(world.n_items),
        "subset_rule": "most popular items",
        "subset_item_ids": [int(x) for x in keep],
        "histories": len(out),
    }
    return replace(
        world,
        item_vec=world.item_vec[keep],
        item_quality=world.item_quality[keep],
        item_price=world.item_price[keep],
        item_cat=cat.astype(np.int32),
        item_cat_l1=cat_l1.astype(np.int32),
        item_pop=world.item_pop[keep],
        l1_centroid=world.l1_centroid[l1_codes],
        hist_items=out,
        meta=meta,
    )


def rl_world(n_items: int | None = None, seed: int = 0) -> World:
    """The fitted world (or a labelled synthetic one when the dataset is absent), optionally restricted."""
    from reco.sim.report import get_world

    world = get_world(seed)
    return world if n_items is None else subset_world(world, n_items)


def describe(world: World) -> str:
    source = world.meta.get("source", "unknown")
    of = world.meta.get("subset_of_items")
    scope = f"{world.n_items:,} most popular of {of:,} items" if of else f"{world.n_items:,} items"
    return f"simulated world ({source}), {scope}, {len(world.hist_items):,} histories"
