-- A renamed raw floor column would arrive as NULL, so a market with mostly empty floors fails the build.
select kind from (
    select kind, count(*) as n, count(floor) as floored, count(total_floors) as totaled
    from {{ ref('fct_deals') }}
    where kind in ('resale', 'presale', 'rent')
    group by kind
)
where n >= 1000 and (floored < 0.95 * n or totaled < 0.95 * n)
