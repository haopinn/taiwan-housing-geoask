-- A floor lies between the basement (-1) and the building's total, and a building has at least one floor.
select deal_id from {{ ref('fct_deals') }}
where floor > total_floors or floor = 0 or floor < -1 or total_floors < 1
