"""The synthetic dataset's demo dressing: pictures, names, prices and reviews for `reco serve demo`."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from urllib.parse import unquote

import numpy as np
import polars as pl
import pytest

from reco.data.synthetic import (
    NOUNS,
    demo_noun,
    demo_reviews,
    dress_for_demo,
    make_catalog_frames,
    make_dataset,
    placeholder_image,
)
from reco.serving.bundles import ADDON_PRICE_CEILING


@pytest.fixture(scope="module")
def dressed(tiny_ds, tiny_frames):
    return dress_for_demo(*tiny_frames)


def test_the_default_dataset_is_the_one_the_test_suite_was_written_against(tiny_ds):
    # The `extras` parameter must not disturb the default: other tests assert on this exact data.
    assert (tiny_ds.n_users, tiny_ds.n_items, len(tiny_ds.item)) == (600, 240, 9806)
    again = make_dataset(extras=0.0)
    assert np.array_equal(again.item, tiny_ds.item) and np.array_equal(again.ts, tiny_ds.ts)


def test_extras_give_an_item_a_second_companion_in_its_own_group():
    plain, rich = make_dataset(), make_dataset(extras=0.5)
    assert len(rich.item) > len(plain.item)

    def together(ds, a, b):
        baskets_a = set(ds.basket[ds.item == a].tolist())
        return len(baskets_a & set(ds.basket[ds.item == b].tolist()))

    assert together(plain, 0, 3) < 5 < together(rich, 0, 3)  # the companion of the next pair along
    assert together(rich, 0, 1) > together(rich, 0, 3)  # the planted pair is still the strongest
    assert together(rich, 38, 37) > 5  # at the end of a group the extra stays inside the group
    assert together(rich, 38, 41) < 5


def test_every_noun_has_a_drawing_that_is_a_self_contained_picture():
    for noun in NOUNS:
        address = placeholder_image(noun, 3)
        head, body = address.split(",", 1)
        assert head == "data:image/svg+xml;charset=utf-8"
        root = ET.fromstring(unquote(body))  # well-formed, or the browser shows a broken image
        assert root.tag.endswith("svg") and len(root) >= 2
        assert "http" not in unquote(body).replace("http://www.w3.org/2000/svg", "")  # nothing is fetched
    assert placeholder_image("lamp", 0) != placeholder_image("lamp", 1)  # the tint changes the picture


def test_dressing_changes_what_a_visitor_reads_and_nothing_else(tiny_frames, dressed):
    plain_items, plain_cats = tiny_frames
    items, cats = dressed
    for column in (
        "item_idx",
        "parent_asin",
        "dept",
        "category_id",
        "category_l1_id",
        "rating_avg",
        "n_train",
    ):
        assert items[column].to_list() == plain_items[column].to_list(), column
    for column in ("category_id", "parent_id", "level", "dept"):
        assert cats[column].to_list() == plain_cats[column].to_list(), column
    assert items.schema == plain_items.schema and cats.schema == plain_cats.schema
    assert all(i.startswith("data:image/svg+xml") for i in items["image_large"])
    assert not any("Shelf" in p or "Group" in p for p in cats["path"])
    assert cats["path"].n_unique() == cats.height  # a path still identifies one category


def test_a_planted_pair_reads_as_a_product_and_its_companion(dressed):
    items, _ = dressed
    row = {r["item_idx"]: r for r in items.iter_rows(named=True)}
    assert "Speaker" in row[0]["title"] and "Charger" in row[1]["title"]
    assert row[0]["category_path"][:2] == ["Electronics", "Audio"]
    assert row[0]["category_path"][2].startswith("Speakers") and row[1]["category_path"][2].startswith(
        "Chargers"
    )
    assert row[1]["title"] in row[0]["features"][1] and row[0]["title"] in row[1]["features"][1]
    for i in range(0, 240, 2):
        group = row[i]["category_l1_id"] - 10
        assert (
            demo_noun(i, group).title() in row[i]["title"]
            and demo_noun(i + 1, group).title() in row[i + 1]["title"]
        )
    assert items["title"].n_unique() == items.height


def test_a_product_can_anchor_a_bundle_with_its_companion_at_demo_prices(dressed):
    items, _ = dressed
    price = items["price"].to_numpy()
    assert price.min() >= 19.99 and price.max() <= 43.99
    even = np.arange(0, 240, 2)
    assert (price[even + 1] <= ADDON_PRICE_CEILING * price[even]).all()


def test_generated_reviews_have_the_shape_of_the_review_file_and_say_what_they_are(tiny_ds):
    reviews = demo_reviews(tiny_ds, per_item=3)
    assert reviews.height == 3 * tiny_ds.n_items and reviews["review_id"].n_unique() == reviews.height
    assert set(reviews.columns) == {
        "review_id", "item_idx", "user_id", "rating", "title", "text", "ts", "verified", "helpful_votes",
    }  # fmt: skip
    assert reviews["item_idx"].dtype == pl.Int32
    assert all("Generated review" in t for t in reviews["text"])
    assert reviews["rating"].is_between(1, 5).all()


def test_the_test_catalog_is_left_as_it_was(tiny_frames):
    items, cats = make_catalog_frames(make_dataset())
    assert items.equals(tiny_frames[0]) and cats.equals(tiny_frames[1])
    assert items["image_large"][0] == "https://img.example/0.jpg"


def test_star_counts_agree_with_the_average_printed_above_them(dressed):
    from reco.data.synthetic import demo_histogram

    items, _ = dressed
    for row in items.select("rating_avg", "rating_count", "r1", "r2", "r3", "r4", "r5").iter_rows(named=True):
        counts = [row[f"r{star}"] for star in range(1, 6)]
        assert sum(counts) == row["rating_count"] and min(counts) >= 0
        mean = sum(star * n for star, n in enumerate(counts, start=1)) / row["rating_count"]
        assert abs(mean - row["rating_avg"]) <= 0.5 / row["rating_count"] + 1e-9, row
    assert (
        items.filter(pl.sum_horizontal(pl.col("r1", "r2", "r3", "r4", "r5") > 0) >= 3).height
        > items.height // 2
    )
    # the edges: no ratings, one rating, the top and the bottom of the scale, an average off the scale
    assert demo_histogram(4.5, 0) == (0, 0, 0, 0, 0)
    assert demo_histogram(5.0, 40) == (0, 0, 0, 0, 40) and demo_histogram(1.0, 7) == (7, 0, 0, 0, 0)
    assert demo_histogram(3.0, 1) == (0, 0, 1, 0, 0)
    assert demo_histogram(9.0, 5) == (0, 0, 0, 0, 5) and demo_histogram(-2.0, 5) == (5, 0, 0, 0, 0)
    for average in (1.2, 2.0, 2.5, 3.3, 4.0, 4.75):
        for count in (1, 2, 9, 10, 57, 1000):
            counts = demo_histogram(average, count)
            mean = sum(star * n for star, n in enumerate(counts, start=1)) / count
            assert sum(counts) == count and abs(mean - average) <= 0.5 / count + 1e-9, (
                average,
                count,
                counts,
            )
