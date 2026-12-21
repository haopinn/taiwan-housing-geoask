-- A floor column renamed in a new release would arrive as NULL, so every year of a market must be mostly filled.
select kind, year(trade_date) as trade_year from {{ ref('fct_deals') }}
where kind in ('resale', 'presale', 'rent')
group by kind, year(trade_date)
having count(*) >= 1000 and least(count(floor), count(total_floors)) < 0.95 * count(*)
