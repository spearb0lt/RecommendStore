-- Click-through by position, per surface: the raw material of a position-bias estimate. A click
-- is matched to the exact slate position it was attributed to.
with shown as (
    select surface, position, request_id, item
    from {{ ref('stg_impressions') }}
    where not is_bot and not is_internal
),

clicked as (
    select distinct request_id, position, item
    from {{ ref('stg_outcomes') }}
    where event_type = 'click' and request_id is not null and not is_bot and not is_internal
)

select
    s.surface,
    s.position,
    count(*) as exposures,
    count(c.request_id) as clicks,
    count(c.request_id) / count(*) as ctr
from shown as s
left join clicked as c
    on s.request_id = c.request_id and s.position = c.position and s.item = c.item
group by s.surface, s.position
