-- Uncleaned deals for training comparisons (load_book(clean=False)).
select deal_id, county, town, building_type, trade_date, total_wan, price_wan_ping, area_ping, rooms, age_years, kind,
    market, record_id, floor, total_floors
from {{ ref('int_deals__uncleaned_deduped') }}
where final_reason is null
order by deal_id
