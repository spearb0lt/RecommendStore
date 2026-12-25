-- Seven-day activity per visitor, one row per visitor and day, for the feature store. Built like
-- fct_item_features_daily: known at the end of the day, with rows for the quiet days that follow.
with daily as (
    select
        visitor_id,
        event_date,
        count(*) filter (where event_type = 'click') as clicks,
        count(*) filter (where event_type = 'add_to_cart') as carts,
        count(*) filter (where event_type = 'purchase') as purchases,
        coalesce(sum(revenue_cents) filter (where event_type = 'purchase'), 0) as revenue_cents
    from {{ ref('stg_outcomes') }}
    where not is_bot and not is_internal and visitor_id is not null
    group by visitor_id, event_date
),

bounds as (
    select visitor_id, min(event_date) as first_day, max(event_date) as last_day
    from daily
    group by visitor_id
),

spine as (
    select
        visitor_id,
        cast(unnest(generate_series(first_day, last_day + interval 7 day, interval 1 day)) as date) as event_date
    from bounds
),

filled as (
    select
        s.visitor_id,
        s.event_date,
        coalesce(d.clicks, 0) as clicks,
        coalesce(d.carts, 0) as carts,
        coalesce(d.purchases, 0) as purchases,
        coalesce(d.revenue_cents, 0) as revenue_cents
    from spine as s
    left join daily as d on s.visitor_id = d.visitor_id and s.event_date = d.event_date
)

select
    visitor_id,
    event_date,
    cast(event_date + interval 1 day as timestamp) at time zone 'UTC' as feature_ts,
    cast(sum(clicks) over w as bigint) as clicks_7d,
    cast(sum(carts) over w as bigint) as carts_7d,
    cast(sum(purchases) over w as bigint) as purchases_7d,
    cast(sum(revenue_cents) over w as bigint) as revenue_cents_7d
from filled
window w as (partition by visitor_id order by event_date rows between 6 preceding and current row)
