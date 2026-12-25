-- One row per shopper action, the newest copy of each event.
{% if lake_has_files('outcomes') %}
with raw as (
    select *
    from read_parquet('{{ lake_files("outcomes") }}', hive_partitioning = true, union_by_name = true)
),

ranked as (
    select
        *,
        row_number() over (partition by event_id order by kafka_offset desc) as copy
    from raw
)

select
    event_id,
    to_timestamp(ts_ms / 1000.0) as event_ts,
    cast(to_timestamp(ts_ms / 1000.0) at time zone 'UTC' as date) as event_date,
    visitor_id,
    request_id,
    position,
    event_type,
    item,
    dwell_ms,
    quantity,
    revenue_cents,
    is_bot,
    is_internal,
    is_simulated
from ranked
where copy = 1
{% else %}
select
    cast(null as varchar) as event_id,
    cast(null as timestamptz) as event_ts,
    cast(null as date) as event_date,
    cast(null as varchar) as visitor_id,
    cast(null as varchar) as request_id,
    cast(null as integer) as position,
    cast(null as varchar) as event_type,
    cast(null as integer) as item,
    cast(null as bigint) as dwell_ms,
    cast(null as integer) as quantity,
    cast(null as bigint) as revenue_cents,
    cast(null as boolean) as is_bot,
    cast(null as boolean) as is_internal,
    cast(null as boolean) as is_simulated
where false
{% endif %}
