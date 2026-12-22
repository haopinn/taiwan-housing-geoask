-- One row per in-scope source row of every market, with its first reason before cleaning and de-duplication.
-- Resale, presale and rent run through the same pattern (macro deal_candidates); only their parameters differ
-- (macro silver_market). `base_reason` is NULL for a row that may become a deal.
with inputs as (select * from {{ ref('stg_silver__inputs') }}),
objects as (select * from {{ ref('silver_objects') }}),
uses as (select * from {{ ref('silver_uses') }}),
types as (select * from {{ ref('silver_building_types') }}),
counties as (select county from {{ ref('silver_counties') }}),
cancel_none as (select value from {{ ref('silver_cancel_none') }}),
-- special: always leaves the deal out. kin: leaves it out unless a transfer word says a presale contract was handed on
-- at its own price, which is a market price.
notes as (
    select list(note) filter (where role = 'special') as special, list(note) filter (where role = 'kin') as kin,
        list(note) filter (where role = 'transfer') as transfer
    from {{ ref('silver_special_notes') }}
),

{{ deal_candidates('resale') }},

{{ deal_candidates('presale') }},

{{ deal_candidates('rent') }}

select * from resale_candidates
union all by name
select * from presale_candidates
union all by name
select * from rent_candidates
