-- Every opened segment has stations, a planned one has none yet, and every point is on the main island (EPSG:3826).
select s.segment_id from {{ ref('rail_segments') }} s
left join {{ ref('rail_stations') }} t using (segment_id)
group by s.segment_id, s.status
having (count(t.station_id) > 0) <> (s.status in ('opened', 'opened_before_2017'))
union all
select station_id from {{ ref('rail_stations') }}
where x not between 150000 and 355000 or y not between 2420000 and 2800000
