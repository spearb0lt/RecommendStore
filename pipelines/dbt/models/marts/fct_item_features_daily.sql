-- Seven-day activity per item, one row per item and day, for the feature store.
--
-- `feature_ts` is the instant the row becomes known: the end of its day. A model that asks for an
-- item's features at noon on the 26th must get the row of the 25th, never one that already holds
-- the 26th's clicks. The feature store joins on this column.
--
-- Days without activity get a row too, up to seven days after an item's last activity, so the
-- window is seen to empty out. Without them the last busy day's sums would be served for as long
-- as the feature store's time-to-live allows.
with daily as (
    select * from {{ ref('fct_item_daily') }}
),

bounds as (
    select item, min(event_date) as first_day, max(event_date) as last_day
    from daily
    group by item
),

spine as (
    select
        item,
        cast(unnest(generate_series(first_day, last_day + interval 7 day, interval 1 day)) as date) as event_date
    from bounds
),

filled as (
    select
        s.item,
        s.event_date,
        coalesce(d.exposures, 0) as exposures,
        coalesce(d.clicks, 0) as clicks,
        coalesce(d.carts, 0) as carts,
        coalesce(d.purchases, 0) as purchases
    from spine as s
    left join daily as d on s.item = d.item and s.event_date = d.event_date
),

windowed as (
    select
        item,
        event_date,
        sum(exposures) over w as exposures_7d,
        sum(clicks) over w as clicks_7d,
        sum(carts) over w as carts_7d,
        sum(purchases) over w as purchases_7d
    from filled
    window w as (partition by item order by event_date rows between 6 preceding and current row)
)

select
    cast(item as bigint) as item,
    event_date,
    cast(event_date + interval 1 day as timestamp) at time zone 'UTC' as feature_ts,
    cast(exposures_7d as bigint) as exposures_7d,
    cast(clicks_7d as bigint) as clicks_7d,
    cast(carts_7d as bigint) as carts_7d,
    cast(purchases_7d as bigint) as purchases_7d,
    case when exposures_7d > 0 then cast(clicks_7d as double) / exposures_7d end as ctr_7d
from windowed
