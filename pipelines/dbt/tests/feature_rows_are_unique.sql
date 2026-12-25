-- One row per entity and day in both feature tables: the feature store's point-in-time join
-- must find exactly one candidate per instant.
select 'item' as entity, cast(item as varchar) as id, event_date, count(*) as n
from {{ ref('fct_item_features_daily') }}
group by item, event_date
having count(*) > 1

union all

select 'visitor' as entity, visitor_id as id, event_date, count(*) as n
from {{ ref('fct_visitor_features_daily') }}
group by visitor_id, event_date
having count(*) > 1
