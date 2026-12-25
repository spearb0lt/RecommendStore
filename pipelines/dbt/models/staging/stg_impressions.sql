-- One row per item shown in a slate. The stream is at-least-once and `reco stream backfill` may
-- send an event again, so the newest copy of each (event, position) is kept.
{% if lake_has_files('impressions') %}
with raw as (
    select *
    from read_parquet('{{ lake_files("impressions") }}', hive_partitioning = true, union_by_name = true)
),

ranked as (
    select
        *,
        row_number() over (partition by event_id, position order by kafka_offset desc) as copy
    from raw
)

select
    md5(event_id || ':' || cast(position as varchar)) as row_key,
    event_id,
    request_id,
    to_timestamp(ts_ms / 1000.0) as event_ts,
    cast(to_timestamp(ts_ms / 1000.0) at time zone 'UTC' as date) as event_date,
    visitor_id,
    surface,
    page_type,
    policy_id,
    policy_version,
    experiment_id,
    variant,
    is_bot,
    is_internal,
    is_simulated,
    fallback_used,
    latency_ms,
    slate_size,
    item,
    position,
    score,
    propensity,
    sampled,
    price
from ranked
where copy = 1
{% else %}
select
    cast(null as varchar) as row_key,
    cast(null as varchar) as event_id,
    cast(null as varchar) as request_id,
    cast(null as timestamptz) as event_ts,
    cast(null as date) as event_date,
    cast(null as varchar) as visitor_id,
    cast(null as varchar) as surface,
    cast(null as varchar) as page_type,
    cast(null as varchar) as policy_id,
    cast(null as varchar) as policy_version,
    cast(null as varchar) as experiment_id,
    cast(null as varchar) as variant,
    cast(null as boolean) as is_bot,
    cast(null as boolean) as is_internal,
    cast(null as boolean) as is_simulated,
    cast(null as boolean) as fallback_used,
    cast(null as double) as latency_ms,
    cast(null as integer) as slate_size,
    cast(null as integer) as item,
    cast(null as integer) as position,
    cast(null as double) as score,
    cast(null as double) as propensity,
    cast(null as boolean) as sampled,
    cast(null as double) as price
where false
{% endif %}
