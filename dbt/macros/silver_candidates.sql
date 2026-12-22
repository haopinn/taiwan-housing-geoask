{#- One pattern turns a release row of any market into a deal candidate; the markets differ only in these parameters.

    input / market     the release files read, and the market a deal is counted in
    trade, total, area the source columns of the trade date, the total and the building area
    floor              the source column of the floor text (移轉層次 for sales, 租賃層次 for rent); the total is 總樓層數
    vocabulary         the scope of silver_objects / silver_uses that keeps a row (and whether its object has parking)
    unlabelled_uses    main-use texts that also mean a home in seasons before 107S1 (ROC year 107). The register wrote
                       them for over a third of the flats sold in 2017 and switched to 住家用 with season 107S1.
    requires_type      the building type must be one of silver_building_types (else the row is out of scope)
    default_type       the type given to a row whose type is not in silver_building_types
    cancellation       a cancellation column is checked
    completion         the completion date is read (it gives the age)
    presale_by_completion  a completion after the trade makes the row a presale contract
    verifies_lease     whole-home leases outside social housing are 'rent', the rest 'rent_reported'
    row_id             how the release row id is read
    price              'net_of_parking': net total / ping / 10,000; 'gross_per_ping': total in 萬 / ping
    finite_price       an infinite unit price is invalid (otherwise the price range catches it)
    signature          'sale' compares object, area in m² and parking; 'lease' compares area in ping
-#}
{% macro silver_market(name) %}
{%- set sale = {"trade": "交易年月日", "total": "總價元", "area": "建物移轉總面積平方公尺", "floor": "移轉層次", "vocabulary": "sale",
                "requires_type": true, "default_type": none, "cancellation": true, "verifies_lease": false,
                "row_id": "coalesce(CAST(r.source_row_id AS VARCHAR), 'None')", "price": "net_of_parking",
                "finite_price": true, "signature": "sale", "unlabelled_uses": []} -%}
{%- set resale = sale.copy() -%}
{%- do resale.update({"input": "sales", "market": "resale", "completion": true, "presale_by_completion": true,
                     "unlabelled_uses": ["", "見其他登記事項", "見其它登記事項"]}) -%}
{%- set presale = sale.copy() -%}
{%- do presale.update({"input": "presale", "market": "presale", "completion": false, "presale_by_completion": false}) -%}
{%- set markets = {
    "resale": resale,
    "presale": presale,
    "rent": {"input": "rent", "market": "rent", "trade": "租賃年月日", "total": "總額元", "area": "建物總面積平方公尺",
             "floor": "租賃層次",
             "vocabulary": "rent", "requires_type": false, "default_type": "other", "cancellation": false,
             "completion": true, "presale_by_completion": false, "verifies_lease": true,
             "row_id": "py_text(CAST(r.source_row_id AS VARCHAR))", "price": "gross_per_ping", "finite_price": false,
             "signature": "lease", "unlabelled_uses": []},
} -%}
{{ return(markets[name]) }}
{% endmacro %}


{% macro deal_candidates(name) %}
{%- set m = silver_market(name) -%}
{%- set ping = ping_sqm() -%}
{{ name }}_parsed as (
    select
        '{{ m.input }}' as market_input, '{{ m.market }}' as market,
        i.release, i.captured_on as released, i.input_index, r.file_row_number,
        lvr_area(r.source_area_description) as county,
        py_text(r."編號") as record_id,
        py_roc_date(py_text(r."{{ m.trade }}")) as trade_date,
        replace(py_text(r."鄉鎮市區"), '台', '臺') as town,
        {{ m.row_id }} as row_id,
        len(list_filter(n.special, lambda note: contains(py_text(r."備註"), note))) > 0
            or (len(list_filter(n.kin, lambda note: contains(py_text(r."備註"), note))) > 0
                and len(list_filter(n.transfer, lambda note: contains(py_text(r."備註"), note))) = 0) as special,
        {% if m.cancellation %}py_text(r."解約情形"){% else %}''{% endif %} as cancel_text,
        o.has_parking,
        py_text(r."交易標的") as object,
        {% if m.default_type %}coalesce(t.code, '{{ m.default_type }}'){% else %}t.code{% endif %} as building_type,
        {% if m.verifies_lease %}py_text(r."出租型態") = '整棟(戶)出租' and not contains(py_text(r."租賃住宅服務"), '社會住宅')
            and t.code is not null{% else %}false{% endif %} as verified_whole,
        py_number(py_text(r."{{ m.total }}")) as total,
        py_number(py_text(r."{{ m.area }}")) as area_sqm,
        {%- if m.vocabulary == "sale" %}
        case when not o.has_parking and py_text(r."車位總價元") = '' then CAST(0 AS DOUBLE)
             else py_number(py_text(r."車位總價元")) end as park_ntd,
        case when not o.has_parking and py_text(r."車位移轉總面積平方公尺") = '' then CAST(0 AS DOUBLE)
             else py_number(py_text(r."車位移轉總面積平方公尺")) end as park_sqm,
        {%- else %}
        CAST(0 AS DOUBLE) as park_ntd, CAST(0 AS DOUBLE) as park_sqm,
        {%- endif %}
        {% if m.completion %}py_roc_date(py_text(r."建築完成年月")){% else %}CAST(NULL AS DATE){% endif %} as completed,
        py_int(py_text(r."建物現況格局-房")) as rooms,
        nullif(py_text(r."都市土地使用分區"), '') as urban_zone,
        nullif(py_text(r."非都市土地使用分區"), '') as rural_zone,
        nullif(py_text(r."非都市土地使用編定"), '') as land_use,
        lvr_zone_group(r."都市土地使用分區", r."非都市土地使用分區") as zone_group,
        case when lvr_floor(r."{{ m.floor }}") > lvr_total_floors(r."總樓層數") then NULL
             else lvr_floor(r."{{ m.floor }}") end as floor,
        lvr_total_floors(r."總樓層數") as total_floors
    from {{ ref('stg_silver__' ~ m.input) }} r
    join inputs i on i.path = r.filename
    cross join notes n
    left join (select object, has_parking from objects where scope = '{{ m.vocabulary }}') o
        on o.object = py_text(r."交易標的")
    left join types t on t.label = py_text(r."建物型態")
    where o.object is not null
      and (py_text(r."主要用途") in (select use from uses where scope = '{{ m.vocabulary }}')
           {%- if m.unlabelled_uses %}
           or (try_cast(regexp_extract(i.path, '/season=([0-9]{3})S[1-4]/', 1) as integer) < 107
               and py_text(r."主要用途") in ('{{ m.unlabelled_uses | join("', '") }}'))
           {%- endif %})
      {% if m.requires_type %}and t.code is not null{% endif %}
      and lvr_area(r.source_area_description) in (select county from counties)
),

{{ name }}_priced as (
    -- No parking needs 0/0 and keeps the totals; with parking both amounts must be positive and are netted out.
    select *,
        net_sqm / {{ ping }} as ping,
        {% if m.price == "net_of_parking" %}net_total / (net_sqm / {{ ping }}) / 10000
        {%- else %}(net_total / 10000) / (net_sqm / {{ ping }}){% endif %} as price
    from (
        select *,
            case when total is null or area_sqm is null or park_ntd is null or park_sqm is null then NULL
                 when has_parking and park_ntd > 0 and park_sqm > 0 then total - park_ntd
                 when not has_parking and park_ntd = 0 and park_sqm = 0 then total end as net_total,
            case when total is null or area_sqm is null or park_ntd is null or park_sqm is null then NULL
                 when has_parking and park_ntd > 0 and park_sqm > 0 then area_sqm - park_sqm
                 when not has_parking and park_ntd = 0 and park_sqm = 0 then area_sqm end as net_sqm
        from {{ name }}_parsed
    )
),

{{ name }}_reasoned as (
    select *,
        case
            when record_id = '' then 'missing_record_id'
            when trade_date is null then 'invalid_date'
            when released is null then 'unknown_release_date'
            when trade_date > {{ silver_as_of() }} or released > {{ silver_as_of() }} then 'future'
            when cancel_text <> '' and cancel_text not in (select value from cancel_none) then 'cancelled'
            when has_parking is null or building_type is null then 'out_of_scope'
            when not coalesce(net_total > 0 and net_sqm > 0
                {%- if m.finite_price %} and isfinite(ping) and isfinite(price) and ping > 0 and price > 0{% endif %},
                false) then 'invalid_price'
        end as base_reason
    from {{ name }}_priced
    {% if m.verifies_lease and not var('silver_include_reported', true) %}where verified_whole{% endif %}
),

{{ name }}_candidates as (
    select market_input, market, county, town, record_id, release, row_id, released, trade_date,
        input_index, file_row_number, special, base_reason,
        urban_zone, rural_zone, land_use, zone_group,  -- not in the signature: a respelled zone or floor is no conflict
        floor, total_floors,
        {% if m.verifies_lease %}case when verified_whole then 'rent' else 'rent_reported' end
        {%- elif m.presale_by_completion %}case when base_reason is null and completed is not null
            and completed > trade_date then 'presale' else market end
        {%- else %}market{% endif %} as kind,
        case when base_reason is null then building_type end as building_type,
        case when base_reason is null then ping end as area_ping,
        case when base_reason is null then rooms end as rooms,
        case when base_reason is null then py_age_years(completed, trade_date) end as age_years,
        case when base_reason is null then price end as price_wan_ping,
        case when base_reason is null then total / 10000 end as total_wan,
        case when base_reason is null then struct_pack(trade_date := trade_date, building_type := building_type,
            {% if m.signature == "sale" %}object := object, total := total, area := area_sqm, park_ntd := park_ntd,
            park_sqm := park_sqm,{% else %}object := CAST(NULL AS VARCHAR), total := total, area := ping,
            park_ntd := CAST(NULL AS DOUBLE), park_sqm := CAST(NULL AS DOUBLE),{% endif %}
            rooms := rooms, age_years := py_age_years(completed, trade_date)) end as signature
    from {{ name }}_reasoned
)
{% endmacro %}
