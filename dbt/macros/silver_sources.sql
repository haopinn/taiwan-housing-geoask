{#- Silver inputs come from scripts/build_silver.py through vars, after its fail-closed schema checks:
    silver_inputs  path of inputs.parquet (input_index, market, path, release, captured_on)
    silver_sources {market: {"files": [...], "columns": [...], "absent": [...]}} for sales, presale and rent
    silver_as_of, silver_include_reported (bool), silver_build_dir, silver_boundary_sha -#}

{% macro silver_source(market) %}
{%- set spec = var('silver_sources', {}).get(market, {}) -%}
{%- set files = spec.get('files', []) -%}
{%- set relation = source('silver_raw', market) -%}
{%- if files | length == 0 %}
select {% for column in spec.get('columns', []) %}CAST(NULL AS VARCHAR) AS "{{ column }}", {% endfor -%}
    CAST(NULL AS VARCHAR) AS filename, CAST(NULL AS BIGINT) AS file_row_number
where false
{%- else %}
select *{% for column in spec.get('absent', []) %}, CAST(NULL AS VARCHAR) AS "{{ column }}"{% endfor %}
from {{ relation }}
{%- endif %}
{% endmacro %}

{% macro silver_inputs() %}
{%- set relation = source('silver_raw', 'inputs') -%}
{%- if var('silver_inputs', '') == '' %}
select CAST(NULL AS BIGINT) AS input_index, CAST(NULL AS VARCHAR) AS market, CAST(NULL AS VARCHAR) AS path,
    CAST(NULL AS VARCHAR) AS release, CAST(NULL AS DATE) AS captured_on
where false
{%- else %}
select input_index, market, path, release, captured_on from {{ relation }}
{%- endif %}
{% endmacro %}

{% macro silver_as_of() %}DATE '{{ var("silver_as_of", "1900-01-01") }}'{% endmacro %}

{% macro ping_sqm() %}(CAST(400 AS DOUBLE) / 121){% endmacro %}

{% macro silver_build_file(name, columns) %}
{#- A Parquet file the build step exported into the build directory; empty with these columns when not built. -#}
{%- set relation = source('silver_raw', name) -%}
{%- if var('silver_build_dir', '') == '' %}
select {% for column, type in columns %}CAST(NULL AS {{ type }}) AS {{ column }}{% if not loop.last %}, {% endif %}{% endfor %}
where false
{%- else %}
select {% for column, type in columns %}CAST({{ column }} AS {{ type }}) AS {{ column }}{% if not loop.last %}, {% endif %}{% endfor %}
from {{ relation }}
{%- endif %}
{% endmacro %}
