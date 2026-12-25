"""The event stream of the local MLOps profile: API -> Kafka -> stream worker -> Parquet lake.

The database stays the system of record (reco/apps/api writes every impression and outcome there
first). The stream is a copy for analytics and features. Nothing here is imported by the serving
path unless a broker address is configured.
"""
