"""A small synthetic dataset and catalog with planted structure.

Users belong to taste groups, each group prefers one block of items, and items inside a block come
in complementary pairs that are bought in the same basket. A correct recommender must recover both
signals, so tests can assert behaviour and not just shapes.

Two things use it: the test suite, and the demo mode of the API (`reco serve demo`), which lets the
store run from a clean clone with no dataset and no trained artifacts. Nothing here is derived from
Amazon Reviews; every product, price and rating is made up.
"""

from __future__ import annotations

import numpy as np

from reco.data.store import Dataset

SYNTHETIC_VERSION = "synthetic"


def make_dataset(
    n_users: int = 600,
    n_groups: int = 6,
    items_per_group: int = 40,
    events_per_user: int = 24,
    noise: float = 0.1,
    seed: int = 0,
    extras: float = 0.0,
) -> Dataset:
    """`extras` is the chance that a basket also holds a third item: the companion of the next pair
    in the same group (the charger of the speaker one shelf along). With it an item has more than
    one thing it is bought with, as real products do; at 0, the default, every item has exactly one
    companion and the generated data is the same as before the parameter existed."""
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
            if extras and rng.random() < extras:
                other = base + 3 if (base + 3) // items_per_group == base // items_per_group else base - 1
                users.append(u)
                items.append(other)
                ts.append(t + 120_000)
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
        version=SYNTHETIC_VERSION,
    )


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


# --------------------------------------------------------------------------------------
# demo dressing: placeholder artwork, readable category names, made-up reviews
# --------------------------------------------------------------------------------------

# One muted colour per adjective; chosen to stay visible when the storefront multiplies the picture
# into its light image well.
_TINTS = ["#5b7fa6", "#6a8f7b", "#b07a5a", "#8c6fa8", "#7f8a99", "#a48a3f", "#4f8f95", "#a86a7a"]

# One drawing per noun, on a 200 by 200 canvas. `{c}` is the item's colour, `{d}` a darker shade.
_GLYPHS = {
    "speaker": '<rect x="62" y="34" width="76" height="132" rx="14" fill="{c}"/>'
    '<circle cx="100" cy="72" r="13" fill="{d}"/><circle cx="100" cy="122" r="24" fill="{d}"/>',
    "kettle": '<path d="M62 78h70l10 84H52z" fill="{c}"/><rect x="78" y="62" width="38" height="16" rx="6" fill="{d}"/>'
    '<path d="M132 92h18a14 14 0 0 1 0 44h-12" fill="none" stroke="{d}" stroke-width="9"/>'
    '<path d="M62 92 38 80l4-9 24 9z" fill="{d}"/>',
    "lamp": '<path d="M76 36h48l22 62H54z" fill="{c}"/><rect x="95" y="98" width="10" height="54" fill="{d}"/>'
    '<rect x="66" y="152" width="68" height="12" rx="6" fill="{d}"/>',
    "backpack": '<rect x="56" y="54" width="88" height="112" rx="22" fill="{c}"/>'
    '<path d="M80 54a20 20 0 0 1 40 0" fill="none" stroke="{d}" stroke-width="9"/>'
    '<rect x="72" y="106" width="56" height="40" rx="9" fill="{d}"/>',
    "notebook": '<rect x="58" y="36" width="92" height="128" rx="8" fill="{c}"/>'
    '<rect x="58" y="36" width="16" height="128" fill="{d}"/>'
    '<rect x="88" y="62" width="46" height="8" rx="4" fill="{d}"/><rect x="88" y="82" width="34" height="8" rx="4" fill="{d}"/>',
    "blender": '<path d="M70 34h60l-9 86H79z" fill="{c}"/><rect x="66" y="120" width="68" height="46" rx="9" fill="{d}"/>'
    '<circle cx="100" cy="143" r="8" fill="{c}"/>',
    "keyboard": '<rect x="28" y="70" width="144" height="62" rx="10" fill="{c}"/>'
    '<g fill="{d}"><rect x="42" y="82" width="14" height="10" rx="2"/><rect x="62" y="82" width="14" height="10" rx="2"/>'
    '<rect x="82" y="82" width="14" height="10" rx="2"/><rect x="102" y="82" width="14" height="10" rx="2"/>'
    '<rect x="122" y="82" width="14" height="10" rx="2"/><rect x="142" y="82" width="14" height="10" rx="2"/>'
    '<rect x="56" y="108" width="88" height="10" rx="2"/></g>',
    "puzzle": '<rect x="46" y="46" width="50" height="50" rx="6" fill="{c}"/><rect x="104" y="46" width="50" height="50" rx="6" fill="{d}"/>'
    '<rect x="46" y="104" width="50" height="50" rx="6" fill="{d}"/><rect x="104" y="104" width="50" height="50" rx="6" fill="{c}"/>'
    '<circle cx="100" cy="71" r="9" fill="{c}"/><circle cx="71" cy="100" r="9" fill="{d}"/>',
    "bottle": '<rect x="88" y="28" width="24" height="26" rx="5" fill="{d}"/>'
    '<path d="M80 54h40l10 26v74a12 12 0 0 1-12 12H82a12 12 0 0 1-12-12V80z" fill="{c}"/>'
    '<rect x="70" y="100" width="60" height="30" fill="{d}"/>',
    "charger": '<rect x="62" y="64" width="76" height="92" rx="16" fill="{c}"/>'
    '<rect x="80" y="36" width="10" height="30" rx="3" fill="{d}"/><rect x="110" y="36" width="10" height="30" rx="3" fill="{d}"/>'
    '<path d="M106 84 86 114h14l-6 24 22-32h-14z" fill="{d}"/>',
}


def _darker(colour: str, factor: float = 0.72) -> str:
    return "#" + "".join(f"{round(int(colour[i : i + 2], 16) * factor):02x}" for i in (1, 3, 5))


def placeholder_image(noun: str, tint: int = 0) -> str:
    """A drawn placeholder for a made-up product, as a self-contained `data:` address: the demo
    store needs no image host. One drawing per noun, one colour per `tint`."""
    from urllib.parse import quote

    colour = _TINTS[tint % len(_TINTS)]
    body = _GLYPHS[noun].format(c=colour, d=_darker(colour))
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">'
        f'<rect width="200" height="200" fill="#ffffff"/>{body}</svg>'
    )
    return "data:image/svg+xml;charset=utf-8," + quote(svg, safe="/:=' ")


# Readable names for the six level-1 groups, in group order (group g belongs to department g % 3:
# electronics, home, toys), each with the product pairs sold in it. The generator plants items 2n
# and 2n + 1 as a pair bought together; the names follow that, so the complement of a speaker reads
# as one.
_GROUPS: list[tuple[str, list[tuple[str, str]]]] = [
    ("Audio", [("speaker", "charger")]),
    ("Kitchen", [("kettle", "bottle"), ("blender", "bottle")]),
    ("Games", [("puzzle", "notebook")]),
    ("Computing", [("keyboard", "charger"), ("notebook", "backpack")]),
    ("Lighting", [("lamp", "charger")]),
    ("Outdoor play", [("backpack", "bottle"), ("puzzle", "backpack")]),
]


def demo_price(item: int) -> float:
    return round(19.99 + (item % 17) * 1.5, 2)


def demo_noun(item: int, group: int) -> str:
    pairs = _GROUPS[group % len(_GROUPS)][1]
    return pairs[(item // 2) % len(pairs)][item % 2]


def demo_histogram(average: float, count: int) -> tuple[int, int, int, int, int]:
    """Counts of 1 to 5 star ratings whose number is `count` and whose mean is `average`.

    The generator draws an item's average and its star counts independently, which a product page
    shows as an average of 3.0 over a chart of five-star ratings. The mean here is the average to
    within half a star spread over all ratings (`0.5 / count`): the closest whole counts can get.
    """
    count = max(int(count), 0)
    if count == 0:
        return (0, 0, 0, 0, 0)
    stars = min(max(float(average), 1.0), 5.0)
    low = min(int(stars), 4)  # the two neighbouring star levels carry the mean
    upper = min(max(round(stars * count) - low * count, 0), count)
    levels = [0, 0, 0, 0, 0]
    levels[low - 1], levels[low] = count - upper, upper
    # Then, twice, a quarter of each middle bar moves out to each neighbour: one rating a star down
    # for every one a star up, which leaves the mean where it is and gives the chart its shape.
    for _ in range(2):
        before = list(levels)
        for level in (1, 2, 3):
            moved = before[level] // 4
            levels[level] -= 2 * moved
            levels[level - 1] += moved
            levels[level + 1] += moved
    return (levels[0], levels[1], levels[2], levels[3], levels[4])


def dress_for_demo(items, cats):
    """The same catalog with drawn pictures and readable category names, for the demo store.

    Item ids, prices, categories and every interaction stay as generated: only what a visitor reads
    or looks at changes, so the planted structure the recommenders learn is untouched.
    """
    import json

    import polars as pl

    from reco.serving.catalog import DEPT_NAMES  # the storefront's department names

    names: dict[int, str] = {}
    by_id = {int(c["category_id"]): c for c in cats.iter_rows(named=True)}
    for cid, c in by_id.items():
        if c["level"] == 0:
            names[cid] = DEPT_NAMES.get(c["dept"], c["name"])
        if c["level"] == 1:
            names[cid] = _GROUPS[(cid - 10) % len(_GROUPS)][0]
    # A shelf is named after what is on it ("Speakers 2", "Kettles & Blenders 1"): a bundle's title
    # is made of shelf names, and "Speakers 2 + Chargers 2" reads as what it is.
    on_shelf: dict[int, list[str]] = {}
    for i, leaf, group in zip(items["item_idx"], items["category_id"], items["category_l1_id"], strict=True):
        noun = demo_noun(int(i), int(group) - 10)
        if noun not in on_shelf.setdefault(int(leaf), []):
            on_shelf[int(leaf)].append(noun)
    shelf_no: dict[tuple[int, str], int] = {}
    for cid in sorted(by_id):
        c = by_id[cid]
        if c["level"] == 2:
            label = " & ".join(f"{n.title()}s" for n in on_shelf.get(cid, [])) or names[int(c["parent_id"])]
            key = (int(c["parent_id"]), label)
            shelf_no[key] = shelf_no.get(key, 0) + 1
            names[cid] = f"{label} {shelf_no[key]}"

    def path(cid: int) -> list[str]:
        out, cur = [], by_id.get(cid)
        while cur is not None:
            out.append(names.get(int(cur["category_id"]), cur["name"]))
            cur = by_id.get(cur["parent_id"]) if cur["parent_id"] is not None else None
        return out[::-1]

    cats = cats.with_columns(
        pl.Series(
            "name", [names.get(int(c), n) for c, n in zip(cats["category_id"], cats["name"], strict=True)]
        ),
        pl.Series("path", [" > ".join(path(int(c))) for c in cats["category_id"]]),
    )
    ids = items["item_idx"].to_list()
    charts = [demo_histogram(a, n) for a, n in zip(items["rating_avg"], items["rating_count"], strict=True)]
    nouns = [demo_noun(i, int(g) - 10) for i, g in zip(ids, items["category_l1_id"], strict=True)]
    pictures = [placeholder_image(noun, i // 2) for i, noun in zip(ids, nouns, strict=True)]
    titles = [
        f"{BRANDS[i % len(BRANDS)]} {ADJECTIVES[(i // 2) % len(ADJECTIVES)].title()} {noun.title()} {100 + i}"
        for i, noun in zip(ids, nouns, strict=True)
    ]
    items = items.with_columns(
        pl.Series("image_large", pictures),
        pl.Series("image_hires", pictures),
        pl.Series("images_json", [json.dumps([{"large": p, "hires": p}]) for p in pictures]),
        pl.Series("category_path", [path(int(c)) for c in items["category_id"]]),
        pl.Series("title", titles),
        # Prices in a narrow band (19.99 to 43.99). A bundle's add-ons may cost at most one and a
        # half times its anchor, so with the generator's wide spread a cheap product could never
        # anchor a bundle with its own companion.
        pl.Series("price", [demo_price(i) for i in ids]),
        # Star counts that agree with the average printed above them.
        *[
            pl.Series(f"r{star}", [c[star - 1] for c in charts], dtype=items[f"r{star}"].dtype)
            for star in range(1, 6)
        ],
        pl.Series(
            "description",
            [
                "A made-up product in the demo catalog. Its price, rating and reviews are generated, "
                "not taken from any real listing."
            ]
            * items.height,
        ),
        pl.Series(
            "features",
            [
                [
                    "Made-up product for the demo catalog",
                    f"Planted companion, which a recommender should find: {titles[i ^ 1]}",
                ]
                for i in ids
            ],
        ),
    )
    return items, cats


_OPINIONS = [
    (5.0, "Does the job", "Arrived quickly and works as described."),
    (4.0, "Good for the price", "Solid, with one or two rough edges."),
    (5.0, "Would buy again", "Using it every day since it arrived."),
    (3.0, "It is fine", "Nothing special, nothing wrong."),
    (2.0, "Not for me", "Smaller than I expected."),
]


def demo_reviews(ds: Dataset, per_item: int = 3):
    """A few generated reviews per item, in the shape of `reviews.parquet`. The text says it is
    generated: nothing here was written by a customer."""
    import polars as pl

    rows = []
    for i in range(ds.n_items):
        for rank in range(per_item):
            rating, title, text = _OPINIONS[(i + rank * 2) % len(_OPINIONS)]
            rows.append(
                {
                    "review_id": i * 1000 + rank,
                    "item_idx": i,
                    "user_id": f"demo-shopper-{(i * 7 + rank) % 600}",
                    "rating": rating,
                    "title": title,
                    "text": f"{text} (Generated review for the demo catalog.)",
                    "ts": 1_600_000_000_000 + (i + rank * 40) * 86_400_000,
                    "verified": rank != 2,
                    "helpful_votes": (i + rank) % 9,
                }
            )
    return pl.DataFrame(rows, schema_overrides={"item_idx": pl.Int32})
