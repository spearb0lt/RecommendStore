"""The feature store of the local MLOps profile: Feast over the event lake's dbt feature tables.

    lake (Parquet) -> dbt (fct_*_features_daily) -> Parquet exports -> Feast offline store
                                                                     -> Feast online store (Valkey or SQLite)

Needs the `mlops` dependency group. Nothing here is imported by the serving path.
"""
