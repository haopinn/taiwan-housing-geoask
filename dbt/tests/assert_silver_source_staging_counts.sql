{{ config(tags=['silver']) }}

{% set staging = {
    'sales': 'stg_silver__sales',
    'presale': 'stg_silver__presale',
    'rent': 'stg_silver__rent',
    'inputs': 'stg_silver__inputs',
    'moa_locations': 'stg_moa__locations',
    'moa_source_links': 'stg_moa__source_links',
    'moa_location_villages': 'stg_moa__location_villages',
    'history_links': 'stg_history__links',
} %}
with comparisons as (
{% for name, model in staging.items() %}
    select
        '{{ name }}' as table_name,
        (select count(*) from {{ source('silver_raw', name) }}) as source_rows,
        (select count(*) from {{ ref(model) }}) as staging_rows
    {% if not loop.last %}union all{% endif %}
{% endfor %}
)
select * from comparisons where source_rows <> staging_rows
