-- Per item and day: how often it was shown and what happened to it. Exposures are counted on
-- the day the slate was served, actions on the day they happened (an action needs no slate: a
-- shopper can reach a product by search). This is the table the feature store reads.
with exposures as (
    select
        event_date,
        item,
        count(*) as exposures,
        count(distinct visitor_id) as visitors_shown,
        avg(position) as mean_position
    from {{ ref('stg_impressions') }}
    where not is_bot and not is_internal
    group by event_date, item
),

actions as (
    select
        event_date,
        item,
        count(*) filter (where event_type = 'click') as clicks,
        count(*) filter (where event_type = 'add_to_cart') as carts,
        count(*) filter (where event_type = 'wishlist') as wishlists,
        count(*) filter (where event_type = 'purchase') as purchases,
        coalesce(sum(quantity) filter (where event_type = 'purchase'), 0) as units,
        coalesce(sum(revenue_cents) filter (where event_type = 'purchase'), 0) as revenue_cents
    from {{ ref('stg_outcomes') }}
    where not is_bot and not is_internal
    group by event_date, item
)

select
    coalesce(e.event_date, a.event_date) as event_date,
    coalesce(e.item, a.item) as item,
    coalesce(e.exposures, 0) as exposures,
    coalesce(e.visitors_shown, 0) as visitors_shown,
    e.mean_position,
    coalesce(a.clicks, 0) as clicks,
    coalesce(a.carts, 0) as carts,
    coalesce(a.wishlists, 0) as wishlists,
    coalesce(a.purchases, 0) as purchases,
    coalesce(a.units, 0) as units,
    coalesce(a.revenue_cents, 0) as revenue_cents
from exposures as e
full outer join actions as a on e.event_date = a.event_date and e.item = a.item
