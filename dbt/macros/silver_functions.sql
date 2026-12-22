{#- DuckDB macros that reproduce the Python cleaning rules the deal book was built with.
    tests/test_silver_functions.py loads the SQL between the macro tags directly and checks it against Python. -#}
{% macro silver_functions() %}
-- str.strip(): every character for which Python's str.isspace() is true, at both ends.
CREATE OR REPLACE MACRO py_strip(s) AS regexp_replace(s,
    '^[\t\n\x0B\x0C\r\x1C-\x1F \x{85}\x{A0}\x{1680}\x{2000}-\x{200A}\x{2028}\x{2029}\x{202F}\x{205F}\x{3000}]+|[\t\n\x0B\x0C\r\x1C-\x1F \x{85}\x{A0}\x{1680}\x{2000}-\x{200A}\x{2028}\x{2029}\x{202F}\x{205F}\x{3000}]+$',
    '', 'g');
-- _text(): a missing value is the empty string.
CREATE OR REPLACE MACRO py_text(s) AS coalesce(py_strip(s), '');
-- float() reads full-width digits as digits. shortcut: other scripts' decimal digits are not mapped, add them if a source ever uses them.
CREATE OR REPLACE MACRO py_digits(s) AS translate(s, '０１２３４５６７８９', '0123456789');
-- The text _number() hands to float(): commas removed, digits mapped, whitespace stripped.
CREATE OR REPLACE MACRO py_number_text(t) AS py_strip(py_digits(replace(t, ',', '')));
-- _number(): Python float() grammar (single underscores between digits allowed), finite values only.
CREATE OR REPLACE MACRO py_number(t) AS CASE
    WHEN regexp_full_match(py_number_text(t),
        '[+-]?(?:[0-9](?:_?[0-9])*(?:\.(?:[0-9](?:_?[0-9])*)?)?|\.[0-9](?:_?[0-9])*)(?:[eE][+-]?[0-9](?:_?[0-9])*)?')
     AND isfinite(TRY_CAST(replace(py_number_text(t), '_', '') AS DOUBLE))
    THEN TRY_CAST(replace(py_number_text(t), '_', '') AS DOUBLE) END;
-- roc_date(): exactly seven ASCII digits YYYMMDD, a real calendar date.
CREATE OR REPLACE MACRO py_roc_date(t) AS CASE WHEN regexp_full_match(t, '[0-9]{7}') THEN
    CAST(try_strptime(CAST(CAST(substr(t, 1, 3) AS INTEGER) + 1911 AS VARCHAR) || substr(t, 4, 4), '%Y%m%d') AS DATE) END;
-- _int(): one to three ASCII digits.
CREATE OR REPLACE MACRO py_int(t) AS CASE WHEN regexp_full_match(t, '[0-9]{1,3}') THEN CAST(t AS BIGINT) END;
-- age_years(): completed years at the trade date; unknown or negative is NULL.
CREATE OR REPLACE MACRO py_age_years(completed, trade) AS CASE WHEN completed IS NULL OR completed > trade THEN NULL
    ELSE CAST(year(trade) - year(completed)
              - CASE WHEN month(trade) * 100 + day(trade) < month(completed) * 100 + day(completed) THEN 1 ELSE 0 END
              AS DOUBLE) END;
-- _county() before the county check: the first matching release suffix is removed.
CREATE OR REPLACE MACRO lvr_area_name(x) AS CASE
    WHEN suffix(x, '不動產買賣') THEN left(x, length(x) - 5)
    WHEN suffix(x, '土地預售屋買賣') THEN left(x, length(x) - 7)
    WHEN suffix(x, '停車場預售屋買賣') THEN left(x, length(x) - 8)
    WHEN suffix(x, '預售屋買賣') THEN left(x, length(x) - 5)
    WHEN suffix(x, '不動產租賃') THEN left(x, length(x) - 5)
    ELSE x END;
CREATE OR REPLACE MACRO lvr_area(description) AS lvr_area_name(replace(py_text(description), '台', '臺'));
-- Zoning text without its parentheses (two levels, either width): Taipei writes the former zone inside them.
CREATE OR REPLACE MACRO zone_outside(t) AS regexp_replace(regexp_replace(t, '[(（][^()（）]*[)）]', '', 'g'), '[(（][^()（）]*[)）]', '', 'g');
-- The same text with only the parentheses that name a former zone (原屬) removed.
CREATE OR REPLACE MACRO zone_without_former(t) AS regexp_replace(t, '[(（][^()（）]*原屬([^()（）]|[(（][^()（）]*[)）])*[)）]', '', 'g');
CREATE OR REPLACE MACRO zone_class(t) AS CASE
    WHEN regexp_matches(t, '^住|住宅') AND regexp_matches(t, '商業|住.{0,3}商([^務]|$)') THEN 'mixed'
    WHEN regexp_matches(t, '^住|住宅') THEN 'residential'
    WHEN regexp_matches(t, '^商([一二三四五六0-9。]|$)|商業') THEN 'commercial'
    WHEN regexp_matches(t, '^工。?$|工業') THEN 'industrial'
    WHEN regexp_matches(t, '^農。?$|農業') THEN 'agricultural'
    ELSE 'other' END;
CREATE OR REPLACE MACRO zone_free_text(urban) AS regexp_replace(py_text(urban), '^都市[：:](其他[：:])?', '');
-- Coarse group of the reported zoning; NULL means the registry gave none. The urban zone counts when both are filled.
CREATE OR REPLACE MACRO lvr_zone_group(urban, rural) AS CASE
    WHEN py_text(urban) = '' AND py_text(rural) = '' THEN NULL
    WHEN py_text(urban) = '' OR starts_with(py_text(urban), '非都市') THEN 'non_urban'
    WHEN zone_class(py_text(zone_outside(zone_free_text(urban)))) <> 'other'
        THEN zone_class(py_text(zone_outside(zone_free_text(urban))))
    ELSE zone_class(py_text(zone_without_former(zone_free_text(urban)))) END;
-- One floor token's value: digits, one Chinese numeral, or X十Y with at most one digit on each side; NULL otherwise.
CREATE OR REPLACE MACRO lvr_token_value(s) AS CASE
    WHEN regexp_full_match(s, '[0-9]+') THEN TRY_CAST(s AS BIGINT)
    WHEN regexp_full_match(s, '[零一二三四五六七八九十]') THEN CAST(strpos('零一二三四五六七八九十', s) - 1 AS BIGINT)
    WHEN regexp_full_match(s, '[零一二三四五六七八九]?十[零一二三四五六七八九]?') THEN CAST(
        10 * CASE WHEN split_part(s, '十', 1) = '' THEN 1 ELSE strpos('零一二三四五六七八九', split_part(s, '十', 1)) - 1 END
        + CASE WHEN split_part(s, '十', 2) = '' THEN 0 ELSE strpos('零一二三四五六七八九', split_part(s, '十', 2)) - 1 END
        AS BIGINT) END;
-- The positive values of the floor tokens; a token directly after 地下 is a basement and is left out.
CREATE OR REPLACE MACRO lvr_floor_values(t) AS list_filter(list_transform(regexp_extract_all(
    regexp_replace(py_digits(py_text(t)), '地下([0-9]+|[零一二三四五六七八九十]+)', '地下', 'g'),
    '[0-9]+|[零一二三四五六七八九十]+'), lambda x: lvr_token_value(x)), lambda v: v > 0);
-- The lowest above-ground floor; -1 for a basement only; NULL when the text names no floor.
CREATE OR REPLACE MACRO lvr_floor(t) AS coalesce(list_min(lvr_floor_values(t)),
    CASE WHEN contains(py_digits(py_text(t)), '地下') THEN CAST(-1 AS BIGINT) END);
-- The number of floors of the building: the whole text is digits, or one Chinese numeral and 層; 0 is NULL.
CREATE OR REPLACE MACRO lvr_total_floors(t) AS nullif(CASE
    WHEN regexp_full_match(py_digits(py_text(t)), '[0-9]+') THEN TRY_CAST(py_digits(py_text(t)) AS BIGINT)
    WHEN regexp_full_match(py_digits(py_text(t)), '[零一二三四五六七八九十]+層') THEN
        lvr_token_value(regexp_extract(py_digits(py_text(t)), '^([零一二三四五六七八九十]+)層$', 1)) END, 0);
{% endmacro %}
