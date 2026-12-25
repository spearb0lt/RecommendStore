-- What each policy did on each surface on each day: slates served, and what shoppers did with
-- them. An action counts for the slate it was attributed to (its request id) and for the day that
-- slate was served. Bots and internal traffic are left out; simulated traffic is kept apart.
with slates as (
    select
        event_date,
        surface,
        policy_id,
        is_simulated,
        request_id,
        any_value(latency_ms) as latency_ms,
        any_value(fallback_used) as fallback_used,
        count(*) as items_shown
    from {{ ref('stg_impressions') }}
    where not is_bot and not is_internal
    group by event_date, surface, policy_id, is_simulated, request_id
),

actions as (
    select
        request_id,
        count(*) filter (where event_type = 'click') as clicks,
        count(*) filter (where event_type = 'add_to_cart') as carts,
        count(*) filter (where event_type = 'purchase') as purchases,
        coalesce(sum(revenue_cents) filter (where event_type = 'purchase'), 0) as revenue_cents
    from {{ ref('stg_outcomes') }}
    where request_id is not null and not is_bot and not is_internal
    group by request_id
)

select
    s.event_date,
    s.surface,
    s.policy_id,
    s.is_simulated,
    count(*) as slates,
    sum(s.items_shown) as items_shown,
    coalesce(sum(a.clicks), 0) as clicks,
    coalesce(sum(a.carts), 0) as carts,
    coalesce(sum(a.purchases), 0) as purchases,
    coalesce(sum(a.revenue_cents), 0) as revenue_cents,
    count(*) filter (where coalesce(a.clicks, 0) > 0) as slates_clicked,
    count(*) filter (where coalesce(a.clicks, 0) > 0) / count(*) as slate_ctr,
    avg(s.latency_ms) as latency_ms_mean,
    quantile_cont(s.latency_ms, 0.95) as latency_ms_p95,
    avg(cast(s.fallback_used as integer)) as fallback_share
from slates as s
left join actions as a on s.request_id = a.request_id
group by s.event_date, s.surface, s.policy_id, s.is_simulated
