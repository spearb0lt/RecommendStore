-- Whether the logged propensities can carry off-policy evaluation: per policy and day, how many
-- shown positions were sampled, and how small their propensities get. A minimum near zero means
-- importance weights explode; a sampled share below one means part of the slate was not random.
select
    event_date,
    policy_id,
    count(*) as positions,
    count(*) filter (where sampled) as sampled_positions,
    count(*) filter (where sampled) / count(*) as sampled_share,
    min(propensity) filter (where sampled) as propensity_min,
    quantile_cont(propensity, 0.01) filter (where sampled) as propensity_p01,
    median(propensity) filter (where sampled) as propensity_median,
    count(*) filter (where sampled and (propensity is null or propensity <= 0 or propensity > 1)) as invalid_propensities
from {{ ref('stg_impressions') }}
where not is_bot and not is_internal
group by event_date, policy_id
