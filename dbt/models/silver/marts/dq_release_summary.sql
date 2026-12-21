-- Release data-quality summary: yearly geocode coverage and zoned deals per kind, no threshold.
select d.kind, cast(year(d.trade_date) as bigint) as year, count(*) as deals,
    count(l.deal_id) as located, cast(count(l.deal_id) as double) / count(*) as coverage,
    count(d.zone_group) as zoned
from {{ ref('fct_deals') }} d
left join {{ ref('fct_located_deals') }} l using (deal_id)
group by d.kind, year(d.trade_date)
order by kind, year
