-- A position cannot be clicked more often than it was shown.
select surface, position, exposures, clicks
from {{ ref('fct_position_ctr') }}
where clicks > exposures
