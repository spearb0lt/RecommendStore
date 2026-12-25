-- A sampled position must carry a propensity in (0, 1]: it was logged at decision time.
select event_date, policy_id, invalid_propensities
from {{ ref('fct_propensity_daily') }}
where invalid_propensities > 0
