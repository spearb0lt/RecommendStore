-- Every served slate is counted once in the daily table: no join fan-out, nothing lost.
with mart as (
    select coalesce(sum(slates), 0) as n from {{ ref('fct_policy_surface_daily') }}
),

staging as (
    select count(distinct request_id) as n
    from {{ ref('stg_impressions') }}
    where not is_bot and not is_internal
)

select mart.n as in_mart, staging.n as in_staging
from mart, staging
where mart.n <> staging.n
