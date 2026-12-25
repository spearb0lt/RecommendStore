"""Where the raw data comes from, and which slices of it the store uses.

Dataset: Amazon Reviews 2023, McAuley Lab, UC San Diego.
    https://amazon-reviews-2023.github.io/

URL patterns and field formats below were checked against the live server on 2026-12-25.
"""

from __future__ import annotations

from dataclasses import dataclass

AMAZON_2023_BASE = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023"


@dataclass(frozen=True)
class Department:
    slug: str  # url-safe id used by the store
    name: str  # display name
    amazon_category: str  # official category file name


DEPARTMENTS: tuple[Department, ...] = (
    Department("electronics", "Electronics", "Electronics"),
    Department("phones", "Phones & Accessories", "Cell_Phones_and_Accessories"),
    Department("home", "Home & Kitchen", "Home_and_Kitchen"),
    Department("beauty", "Beauty", "Beauty_and_Personal_Care"),
    Department("sports", "Sports & Outdoors", "Sports_and_Outdoors"),
    Department("toys", "Toys & Games", "Toys_and_Games"),
    Department("games", "Video Games", "Video_Games"),
    Department("office", "Office", "Office_Products"),
)

DEPT_BY_SLUG = {d.slug: d for d in DEPARTMENTS}


def ratings_5core_url(category: str) -> str:
    """Official 5-core ratings: CSV with columns user_id, parent_asin, rating, timestamp (ms)."""
    return f"{AMAZON_2023_BASE}/benchmark/5core/rating_only/{category}.csv.gz"


def meta_url(category: str) -> str:
    """Item metadata: one JSON object per line, keyed by parent_asin."""
    return f"{AMAZON_2023_BASE}/raw/meta_categories/meta_{category}.jsonl.gz"


def reviews_url(category: str) -> str:
    """Full review text. 26 GB across the eight departments; only read from Colab."""
    return f"{AMAZON_2023_BASE}/raw/review_categories/{category}.jsonl.gz"
