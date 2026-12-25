"""Feast feature definitions and the handful of operations the pipeline needs.

Two feature views, both seven-day activity windows built by dbt from the event lake
(pipelines/dbt/models/marts/fct_item_features_daily.sql and fct_visitor_features_daily.sql):

    item_activity_7d      exposures, clicks, carts, purchases, click-through rate   per item
    visitor_activity_7d   clicks, carts, purchases, revenue                         per visitor

Point-in-time correctness rests on one column. Each row's `feature_ts` is the END of the day it
summarises, the first instant at which it could have been known, and Feast joins on it: a training
example dated noon on the 26th gets the row that closed on the 25th. The time-to-live is two days,
so a value older than that reads as missing instead of being passed off as current.

The repository configuration is built in code, not kept in a feature_store.yaml, so that every
path is absolute (the user profile path has a space in it) and the online store can be chosen per
call: SQLite needs nothing running; Valkey is the local stack's cache (Feast's Redis store speaks
its protocol; checked against Valkey 9.2.2, see docs/mlops.md).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from reco import config

FEAST_DIR = config.ARTIFACTS / "feast"
PROJECT = "recommendstore"
TTL = timedelta(days=2)
VALKEY = "127.0.0.1:6380"  # the `core` Compose profile publishes Valkey here

ITEM_FEATURES = ("exposures_7d", "clicks_7d", "carts_7d", "purchases_7d", "ctr_7d")
VISITOR_FEATURES = ("clicks_7d", "carts_7d", "purchases_7d", "revenue_cents_7d")
TABLES = {
    "item_activity_7d": ("fct_item_features_daily", "item", ITEM_FEATURES),
    "visitor_activity_7d": ("fct_visitor_features_daily", "visitor_id", VISITOR_FEATURES),
}


def export_feature_tables(warehouse: Path, out_dir: Path | None = None) -> dict[str, Path]:
    """Copy the two dbt feature tables out of the DuckDB warehouse into Parquet files Feast reads.

    Returns view name -> file. A table with no rows still gives a file (with the right columns).
    """
    import duckdb

    out_dir = Path(out_dir or FEAST_DIR / "data")
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    con = duckdb.connect(str(warehouse), read_only=True)
    try:
        for view, (table, key, features) in TABLES.items():
            path = out_dir / f"{view}.parquet"
            columns = ", ".join([key, "feature_ts", *features])
            target = path.as_posix().replace("'", "''")
            con.execute(
                f"COPY (SELECT {columns} FROM {table} ORDER BY feature_ts, {key}) "
                f"TO '{target}' (FORMAT parquet, COMPRESSION zstd)"
            )
            written[view] = path
    finally:
        con.close()
    return written


def definitions(data_dir: Path) -> dict[str, Any]:
    """The Feast objects: two entities, two sources, two feature views, one feature service."""
    from feast import Entity, FeatureService, FeatureView, Field, FileSource, ValueType
    from feast.types import Float64, Int64

    data_dir = Path(data_dir)
    item = Entity(
        name="item", join_keys=["item"], value_type=ValueType.INT64, description="Catalog item index."
    )
    visitor = Entity(
        name="visitor",
        join_keys=["visitor_id"],
        value_type=ValueType.STRING,
        description="Visitor id (an opaque random id; not an account, not an email).",
    )
    item_source = FileSource(
        name="item_activity_7d_source",
        path=(data_dir / "item_activity_7d.parquet").as_posix(),
        timestamp_field="feature_ts",
        description="dbt: fct_item_features_daily. feature_ts is the end of the summarised day.",
    )
    visitor_source = FileSource(
        name="visitor_activity_7d_source",
        path=(data_dir / "visitor_activity_7d.parquet").as_posix(),
        timestamp_field="feature_ts",
        description="dbt: fct_visitor_features_daily. feature_ts is the end of the summarised day.",
    )
    item_view = FeatureView(
        name="item_activity_7d",
        entities=[item],
        ttl=TTL,
        schema=[
            Field(name="exposures_7d", dtype=Int64, description="Times shown in a slate, last 7 days."),
            Field(name="clicks_7d", dtype=Int64),
            Field(name="carts_7d", dtype=Int64),
            Field(name="purchases_7d", dtype=Int64),
            Field(
                name="ctr_7d",
                dtype=Float64,
                description="clicks_7d / exposures_7d; missing when never shown.",
            ),
        ],
        source=item_source,
        online=True,
        description="Seven-day activity per item from the event lake.",
    )
    visitor_view = FeatureView(
        name="visitor_activity_7d",
        entities=[visitor],
        ttl=TTL,
        schema=[
            Field(name="clicks_7d", dtype=Int64),
            Field(name="carts_7d", dtype=Int64),
            Field(name="purchases_7d", dtype=Int64),
            Field(name="revenue_cents_7d", dtype=Int64),
        ],
        source=visitor_source,
        online=True,
        description="Seven-day activity per visitor from the event lake.",
    )
    service = FeatureService(
        name="activity_v1",
        features=[item_view, visitor_view],
        description="What a ranker would read about the item and the visitor at request time.",
    )
    return {
        "entities": [item, visitor],
        "sources": [item_source, visitor_source],
        "views": [item_view, visitor_view],
        "services": [service],
    }


def open_store(
    repo_dir: Path | None = None, online: str = "sqlite", valkey: str = VALKEY, project: str = PROJECT
) -> Any:
    """A FeatureStore whose registry and SQLite files live under `repo_dir` (default artifacts/feast).

    online = "sqlite" (a file, nothing to run) or "valkey" (the Compose `core` profile's cache).
    `project` is the name Feast prefixes its online keys with; a test passes one of its own so it
    shares a Valkey with the store's real keys without touching them.
    """
    from feast import FeatureStore, RepoConfig
    from feast.infra.offline_stores.dask import DaskOfflineStoreConfig
    from feast.infra.online_stores.redis import RedisOnlineStoreConfig
    from feast.infra.online_stores.sqlite import SqliteOnlineStoreConfig

    repo_dir = Path(repo_dir or FEAST_DIR)
    repo_dir.mkdir(parents=True, exist_ok=True)
    if online == "sqlite":
        online_config: Any = SqliteOnlineStoreConfig(path=(repo_dir / "online.db").as_posix())
    elif online == "valkey":
        online_config = RedisOnlineStoreConfig(
            connection_string=valkey, key_ttl_seconds=int(TTL.total_seconds()) * 4
        )
    else:
        raise ValueError(f"unknown online store {online!r}; use 'sqlite' or 'valkey'")
    cfg = RepoConfig(
        project=project,
        provider="local",
        registry=(repo_dir / "registry.db").as_posix(),
        online_store=online_config,
        offline_store=DaskOfflineStoreConfig(),
        entity_key_serialization_version=3,
        repo_path=repo_dir,
    )
    return FeatureStore(config=cfg)


def apply(store: Any, data_dir: Path | None = None) -> dict[str, Any]:
    """Register the definitions. Idempotent."""
    defs = definitions(Path(data_dir or FEAST_DIR / "data"))
    store.apply([*defs["entities"], *defs["sources"], *defs["views"], *defs["services"]])
    return defs


def materialize(
    store: Any, end: datetime | None = None, start: datetime | None = None
) -> tuple[datetime, datetime]:
    """Load the newest feature rows up to `end` into the online store.

    The window starts one time-to-live before `end` by default: an older row could not be served
    anyway. Returns the window."""
    end = end or datetime.now(UTC)
    start = start or end - TTL
    store.materialize(start_date=start, end_date=end)
    return start, end


def feature_refs(view: str) -> list[str]:
    return [f"{view}:{name}" for name in TABLES[view][2]]


def online_item(store: Any, items: list[int]) -> dict[str, list[Any]]:
    return store.get_online_features(
        features=feature_refs("item_activity_7d"), entity_rows=[{"item": int(i)} for i in items]
    ).to_dict()


def online_visitor(store: Any, visitors: list[str]) -> dict[str, list[Any]]:
    return store.get_online_features(
        features=feature_refs("visitor_activity_7d"), entity_rows=[{"visitor_id": str(v)} for v in visitors]
    ).to_dict()


def historical_items(store: Any, items: list[int], at: list[datetime]) -> Any:
    """Item features as of each (item, instant) pair: the point-in-time join. Returns a pandas frame."""
    import pandas as pd

    entity_df = pd.DataFrame(
        {"item": [int(i) for i in items], "event_timestamp": pd.to_datetime(at, utc=True)}
    )
    return store.get_historical_features(
        entity_df=entity_df, features=feature_refs("item_activity_7d")
    ).to_df()
