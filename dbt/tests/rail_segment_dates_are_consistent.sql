-- Opening and approval days agree with the status, are in order, and every day has its source.
select segment_id, status from {{ ref('rail_segments') }}
where (status = 'opened') <> (opened_on is not null)
   or opened_on < date '2017-01-01'
   or (status = 'approved' and plan_approved_on is null)
   or (status = 'feasibility' and (feasibility_approved_on is null or plan_approved_on is not null))
   or (opened_on is null) <> (opened_source is null)
   or (plan_approved_on is null) <> (plan_source is null)
   or (feasibility_approved_on is null) <> (feasibility_source is null)
   or feasibility_approved_on > plan_approved_on
   or plan_approved_on > opened_on
   or greatest(opened_on, plan_approved_on, feasibility_approved_on) > checked_on
