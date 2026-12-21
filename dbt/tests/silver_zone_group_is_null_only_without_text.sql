-- A deal has a zone group exactly when a zone was reported: unknown is NULL, never "other".
select deal_id from {{ ref('fct_deals') }}
where (zone_group is null) <> (urban_zone is null and rural_zone is null)
