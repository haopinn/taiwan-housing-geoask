"""統計與圖表｜直方圖、走勢與散點圖的數字和人工算好的答案一致；不安全或寫錯的公式在查詢前就拒絕。

Acceptance tests for app.charts. Expected values are worked out by hand from the fixtures in test_analysis_query.
"""
import json
import sys
import types
from collections import Counter
from contextlib import closing
from datetime import date

import pytest
from hypothesis import given, settings, strategies as st
from pydantic import ValidationError

from app.analysis_query import open_connection
from app.charts import AREA_FIELDS, AREA_FORMULA_FIELDS, MAX_CONSTANT, NUMERIC, ChartRequest, _fields_in, create_chart, parse_formula
from test_analysis_query import PLACE, TODAY, X, Y, book, deal, points, query
from test_chart_regions import PLACE as REGION_PLACE, connect, sale

RECENT = date(2026, 6, 1)


def build(req, data=None, located=None, years=None, **changes):
    data = book() if data is None else data
    located = points() if located is None else located
    with closing(open_connection(data, located)) as con:
        return create_chart(con, ChartRequest(**req), query(**changes), PLACE, TODAY, years=years)


def build_regions(req, *groups, years=(2023, 2025)):
    """Regional chart over real synthetic district rows (same rows as tests/test_chart_regions)."""
    with closing(connect(*groups)) as con:
        return create_chart(con, ChartRequest(**req), query(), REGION_PLACE, TODAY, years=years)


SPREAD = "price_cagr - gross_rental_yield"
RENT_RATIO = "rent_per_ping * 12 / (price_wan_ping * 10000) * 100"


# The fixture's district 信義區 has five deals in the 12-month window: totals 1000, 1200, 1500, 1800, 2000.
# Deal 6 (2025-12-09) is one day outside the window; deal 7 is in 大安區.

def test_hist_total_wan_width_500_counts_left_closed_right_open_bins():
    result = build({"kind": "hist", "x": "total_wan", "bin_width": 500, "scope": "district"})
    assert result["n"] == 5
    assert [row["n"] for row in result["rows"] if row["n"]] == [2, 2, 1]   # [1000,1500), [1500,2000), [2000,2500)
    assert result["rows"][0]["x"] == "1,000–1,500" and result["rows"][0]["from"] == 1000.0
    assert result["bin_rule"] == "左閉右開 [from, to)"
    assert result["x_unit"] == "萬元" and result["y_unit"] == "件"


def test_hist_boundary_values_fall_in_the_bin_that_starts_at_them():
    many = [deal(i, "信義區", "highrise", RECENT, total, 50, 5.0) for i, total in enumerate([499, 500, 999, 1000], 1)]
    result = build({"kind": "hist", "x": "total_wan", "bin_width": 500, "scope": "district"},
                   data=book(many, ()), located=points([]))
    assert [(row["from"], row["n"]) for row in result["rows"]] == [(0.0, 1), (500.0, 2), (1000.0, 1)]


def test_hist_refuses_more_than_200_bins_before_allocating_them():
    with pytest.raises(ValueError, match="分組數超過 200 組"):
        build({"kind": "hist", "x": "total_wan * 1000000", "bin_width": 1, "scope": "district"})


def test_hist_percent_sums_to_one_hundred():
    result = build({"kind": "hist", "x": "total_wan", "bin_width": 500, "percent": True, "scope": "district"})
    assert [row["y"] for row in result["rows"] if row["n"]] == [40.0, 40.0, 20.0]
    assert result["y_unit"] == "%" and result["title"].endswith("（占比）")


def test_scatter_area_ping_against_total_over_area_includes_30_40():
    result = build({"kind": "scatter", "x": "area_ping", "y": "total_wan / area_ping", "scope": "district"})
    assert any(row["x"] == 30.0 and row["y"] == pytest.approx(40.0) for row in result["rows"])
    assert result["n"] == 5 and result["y_unit"] == "萬元/坪" and result["x_unit"] == "坪"


def test_scatter_area_against_total_and_colour_by_building_type():
    result = build({"kind": "scatter", "x": "area_ping", "y": "total_wan", "color": "building_type",
                    "scope": "district"})
    assert {row["color"] for row in result["rows"]} == {"highrise", "apartment", "midrise"}
    assert sorted(row["y"] for row in result["rows"]) == [1000.0, 1200.0, 1500.0, 1800.0, 2000.0]


def test_rent_formula_is_scaled_and_unit_labelled_per_month():
    rents = [deal(1, "信義區", "highrise", RECENT, 3, 0.1, 5.0, "rent"),
             deal(2, "信義區", "highrise", RECENT, 3, 0.1, 5.0, "rent")]
    result = build({"kind": "scatter", "x": "area_ping", "y": "total_wan / area_ping", "scope": "district"},
                   data=book(rents, ()), located=points([]), kind="rent")
    assert result["y_unit"] == "元/坪/月" and result["market"] == "rent"
    assert [row["y"] for row in result["rows"]] == [1000.0, 1000.0]   # 3 萬元 = 30,000 元 over 30 坪


def test_line_by_year_uses_full_period_medians_and_withholds_thin_years():
    result = build({"kind": "line", "x": "time", "y": "total_wan", "scope": "district"}, months=60)
    assert result["grain"] == "year"
    by_year = {row["x"]: row for row in result["rows"]}
    assert sorted(by_year) == ["2021", "2022", "2023", "2024", "2025", "2026"]
    assert by_year["2026"]["n"] == 5 and by_year["2026"]["y"] == 1500.0
    assert by_year["2025"]["n"] == 1 and by_year["2025"]["y"] is None
    assert by_year["2025"]["flag"] == "樣本偏少（n<20）"
    assert by_year["2023"]["n"] == 0 and by_year["2023"]["y"] is None
    assert any("2021" in warning for warning in result["warnings"])   # window starts mid-year
    assert any("2026" in warning for warning in result["warnings"])   # window ends before year end


def test_auto_grain_is_quarterly_up_to_three_years_and_yearly_since_2017():
    line = {"kind": "line", "x": "time", "y": "total_wan", "scope": "district"}
    assert build(line, months=36)["grain"] == "quarter"
    assert build(line, months=37)["grain"] == "year"
    assert build(line, months="since_2017")["grain"] == "year"


def test_line_defaults_to_quarters_for_a_one_year_window():
    result = build({"kind": "line", "x": "time", "y": "total_wan", "scope": "district"})
    assert result["grain"] == "quarter"
    assert [row["x"] for row in result["rows"]] == ["2025-Q4", "2026-Q1", "2026-Q2", "2026-Q3", "2026-Q4"]
    counts = {row["x"]: row["n"] for row in result["rows"]}
    assert counts == {"2025-Q4": 0, "2026-Q1": 0, "2026-Q2": 1, "2026-Q3": 3, "2026-Q4": 1}
    assert all(row["y"] is None for row in result["rows"])          # every quarter is under 5 deals
    assert any("2026-Q4" in warning for warning in result["warnings"])


def test_quarterly_price_median_keeps_gaps():
    sales = [deal(i, "信義區", "highrise", date(2026, 8, 1), 1000 + i, 50 + i) for i in range(24)]
    result = build({"kind": "line", "x": "time", "y": "price_wan_ping", "scope": "district"},
                   data=book(sales, ()), located=points([]))
    assert [row["y"] for row in result["rows"]] == [None, None, None, 61.5, None]


def test_scope_bar_medians_include_nearby_sales_in_district():
    prices = [60, 70, 80, 90, 100, 20, 30, 40, 50, 55]
    sales = [deal(i, "信義區", "highrise", RECENT, 30 * price, price) for i, price in enumerate(prices)]
    located = points([("r1", str(i), X + (10 if i < 5 else 3000), Y) for i in range(len(prices))])
    result = build({"kind": "bars", "x": "scope", "y": "price_wan_ping"}, book(sales, ()), located)
    assert [row["y"] for row in result["rows"]] == [80, 57.5]


def test_bars_by_scope_use_located_deals_on_both_sides():
    result = build({"kind": "bars", "x": "scope", "stat": "count", "scope": "nearby"})
    assert [row["n"] for row in result["rows"]] == [3, 3]    # nearby: deals 1, 2, 7; district: deals 1, 2, 3
    assert result["rows"][1]["x"].endswith("（有座標）")


def test_line_colour_by_scope_compares_located_deals_without_adding_counts():
    result = build({"kind": "line", "x": "time", "y": "total_wan", "color": "scope"})
    colours = {row["color"] for row in result["rows"]}
    assert len(colours) == 2 and any(colour.endswith("（有座標）") for colour in colours)
    assert result["n"] is None and result["missing"] is None
    assert "附近與行政區的成交可能重疊，兩範圍各自列示筆數，不加總。" in result["warnings"]


def test_scope_colour_is_refused_outside_line_charts():
    with pytest.raises(ValueError, match="只有折線圖可用 color=scope"):
        build({"kind": "bars", "x": "building_type", "stat": "count", "color": "scope", "scope": "district"})


def test_area_fields_are_refused_at_local_grain_and_unknown_fields_are_helpful():
    with pytest.raises(ValueError, match="請用圖釘附近的小區域或縣市比較"):
        build({"kind": "scatter", "x": "price_cagr", "y": "total_wan", "scope": "district"})
    with pytest.raises(ValueError, match="公式不能使用「bogus」"):
        build({"kind": "scatter", "x": "area_ping", "y": "total_wan / bogus", "scope": "district"})


def test_area_formula_error_lists_each_field_once():
    with pytest.raises(ValueError) as error:
        parse_formula("bogus", AREA_FORMULA_FIELDS)
    listed = str(error.value).split("可用欄位：")[1].rstrip("。").split("、")
    assert set(listed) == {*NUMERIC, *AREA_FIELDS} and len(listed) == len(set(listed))


def test_bars_by_building_type_count():
    result = build({"kind": "bars", "x": "building_type", "stat": "count", "scope": "district"})
    assert [(row["x"], row["n"]) for row in result["rows"]] == [("公寓", 1), ("華廈", 2), ("住宅大樓", 2)]


def test_scatter_points_are_capped_and_stable_but_count_everything():
    many = [deal(i, "信義區", "highrise", RECENT, 1000 + i, 50 + i % 7, 5.0) for i in range(400)]
    req = {"kind": "scatter", "x": "area_ping", "y": "total_wan", "scope": "district"}
    first = build(req, data=book(many, ()), located=points([]))
    second = build(req, data=book(many, ()), located=points([]))
    assert first["rows"] == second["rows"] and len(first["rows"]) == 300
    assert first["n"] == 400 and any("300" in warning for warning in first["warnings"])


def test_formula_dividing_by_zero_is_null_not_an_error():
    result = build({"kind": "scatter", "x": "area_ping", "y": "total_wan / (rooms - rooms)", "scope": "district"})
    assert result["rows"] == [] and result["n"] == 0
    assert "此範圍沒有符合條件的成交。" in result["warnings"]


def test_every_sql_entry_replays_with_its_parameters():
    with closing(open_connection(book(), points())) as con:
        result = create_chart(con, ChartRequest(kind="hist", x="total_wan / 2", bin_width=250, scope="district"),
                              query(), PLACE, TODAY)
        assert result["sql"] and result["sql"][0]["params"]
        for entry in result["sql"]:
            con.execute(entry["sql"], entry["params"]).fetchall()
    json.dumps(result)


@pytest.mark.parametrize("text", [
    "__import__('os')", "exp(total_wan)", "total_wan ** 2", "-total_wan", "total_wan;", "1e3",
    "total_wan + 'x'", "county * 2", "lambda", "total_wan.real", "x" * 81, "(((((((area_ping)))))))",
    "9999999 * area_ping", "total_wan +", "()", "total_wan)", "", "   ",
])
def test_unsafe_or_malformed_formulas_are_refused_before_any_sql(text):
    with pytest.raises(ValueError):
        ChartRequest(kind="scatter", x="area_ping", y=text)
    with pytest.raises(ValueError):
        parse_formula(text)


def test_request_shape_is_strict():
    with pytest.raises(ValidationError):
        ChartRequest(kind="hist", x="total_wan", foo=1)            # extra field
    with pytest.raises(ValidationError):
        ChartRequest(kind="hist", x="total_wan", bin_width="500")  # strict: no string coercion
    with pytest.raises(ValidationError):
        ChartRequest(kind="pie", x="total_wan")                    # chart kind outside the whitelist
    with pytest.raises(ValidationError):
        ChartRequest(kind="hist", x="total_wan", scope="city")     # scope outside the whitelist
    with pytest.raises(ValidationError):
        ChartRequest(kind="hist", x="total_wan", bin_width=0)      # width must be positive


@pytest.mark.parametrize("req,message", [
    ({"kind": "line", "x": "age_years", "y": "total_wan"}, "折線圖的 x 必須是 time"),
    ({"kind": "line", "x": "time"}, "需要 y"),
    ({"kind": "hist", "x": "total_wan", "y": "area_ping"}, "不使用 y"),
    ({"kind": "hist", "x": "building_type"}, "直方圖的 x 必須是數值"),
    ({"kind": "hist", "x": "total_wan / area_ping"}, "請指定 bin_width"),
    ({"kind": "scatter", "x": "area_ping", "y": "total_wan", "stat": "mean"}, "不使用 stat"),
    ({"kind": "scatter", "x": "area_ping", "y": "total_wan", "grain": "year"}, "不使用 grain"),
    ({"kind": "bars", "x": "county", "y": "total_wan", "grain": "year"}, "不使用 grain"),
    ({"kind": "bars", "x": "scope", "y": "total_wan", "color": "county"}, "範圍長條圖不能再分色"),
    ({"kind": "bars", "x": "building_type", "y": "total_wan", "stat": "count"}, "統計為筆數時不需要 y"),
    ({"kind": "scatter", "x": "area_ping", "y": "total_wan + age_years"}, "單位不同"),
    ({"kind": "scatter", "x": "area_ping", "y": "total_wan - area_ping"}, "單位不同"),
    ({"kind": "scatter", "x": "area_ping", "y": "total_wan", "scope": "county"}, "區域比較的 x、y 只能是"),
    ({"kind": "line", "x": "time", "y": "total_wan", "scope": "mainland"}, "只支援散點圖"),
])
def test_incompatible_combinations_fail_with_a_chinese_reason(req, message):
    with pytest.raises(ValueError, match=message):
        build(req)


def test_unknown_market_is_refused():
    with pytest.raises(ValueError, match="不支援的市場"):
        build({"kind": "hist", "x": "total_wan", "bin_width": 500}, kind="sale")


def test_rent_hist_needs_an_explicit_bin_width():
    with pytest.raises(ValueError, match="請指定 bin_width"):
        build({"kind": "hist", "x": "total_wan"}, kind="rent")


def test_county_comparison_needs_full_years_before_it_asks_for_regions():
    with pytest.raises(ValueError, match="完整年份不足"):
        build({"kind": "scatter", "x": "price_cagr", "y": "gross_rental_yield", "scope": "county"}, years=None)


def test_county_comparison_flags_estimates_and_keeps_labels_and_counts(monkeypatch):
    records = [
        {"county": "臺北市", "town": "信義區", "price_cagr": 3.2, "gross_rental_yield": 2.5,
         "price_wan_ping": 60.0, "rent_per_ping": 1200.0, "n_start": 12, "n_end": 20, "n_rent": 8, "selected": True},
        {"county": "臺北市", "town": "大安區", "price_cagr": None, "gross_rental_yield": 2.1,
         "price_wan_ping": 70.0, "rent_per_ping": 1300.0, "n_start": 30, "n_end": 35, "n_rent": 10, "selected": False},
    ]
    exclusions = [{"county": "臺北市", "town": "萬華區", "reason": "2021 年成交不足 5 筆"}]
    sql = [{"name": "regions", "sql": "SELECT 1", "params": {}}]
    fake = types.ModuleType("app.chart_regions")
    fake.district_metrics = lambda con, q, place, scope, start, end, boundary: (records, exclusions, sql)
    monkeypatch.setitem(sys.modules, "app.chart_regions", fake)

    swapped = build({"kind": "scatter", "x": "gross_rental_yield", "y": "price_cagr", "color": "county",
                     "scope": "county"}, years=(2021, 2026))
    assert [(row["x"], row["y"]) for row in swapped["rows"]] == [(2.5, 3.2)]
    row = swapped["rows"][0]
    assert row["label"] == "臺北市信義區" and row["selected"] is True and row["color"] == "臺北市"
    assert (row["n_start"], row["n_end"], row["n_rent"]) == (12, 20, 8)
    assert row["flag"].startswith("估計值，非預測") and "n<20" in row["flag"]
    assert swapped["missing"] == 1 and swapped["excluded"] == exclusions and swapped["sql"] == sql
    assert swapped["estimate"] is True and any("非預測" in w for w in swapped["warnings"])
    assert swapped["window"] == {"start_year": 2021, "end_year": 2026} and swapped["x_unit"] == "%"

    ratio = build({"kind": "scatter", "x": "price_cagr", "y": "price_wan_ping", "scope": "mainland"},
                  years=(2021, 2026))
    assert [(row["x"], row["y"]) for row in ratio["rows"]] == [(3.2, 60.0)]
    assert ratio["missing"] == 1 and ratio["scope_label"] == "全臺本島"


def test_regional_yield_uses_final_year_price_and_converts_wan_to_yuan():
    result = build_regions({"kind": "scatter", "scope": "county", "x": "price_cagr", "y": "gross_rental_yield"},
                           sale("臺北市", "信義區", 2023, 50, 20), sale("臺北市", "信義區", 2025, 40, 20),
                           sale("臺北市", "信義區", 2025, 0.1, 20, kind="rent"))
    (row,) = result["rows"]
    assert row["x"] == pytest.approx(((40 / 50) ** 0.5 - 1) * 100)
    assert row["y"] == pytest.approx(3)


def test_regional_formulas_are_accepted_and_evaluated_per_region():
    groups = [sale("臺北市", "信義區", 2023, 100, 20), sale("臺北市", "信義區", 2025, 121, 20),
              sale("臺北市", "信義區", 2025, 0.1, 20, kind="rent")]
    result = build_regions({"kind": "scatter", "scope": "county", "x": SPREAD, "y": RENT_RATIO}, *groups)
    (row,) = result["rows"]
    assert row["x"] == pytest.approx(10 - 120 / 121)   # price_cagr 10 %, yield 120/121 %
    assert row["y"] == pytest.approx(120 / 121)         # 1,000 元/坪/月 × 12 ÷ (121 萬元/坪 × 10,000) × 100
    assert result["excluded"] == [] and result["n"] == 1
    assert result["x_unit"] == "%" and result["y_unit"] == "元/月/萬元"
    assert result["x_label"] == "公式 price_cagr - gross_rental_yield（來源單位：price_cagr %、gross_rental_yield %）"
    assert any("不做單位換算" in warning for warning in result["warnings"])


@pytest.mark.parametrize("x,scope,message", [
    ("price_cagr - total_wan", "county", "不能混入成交欄位"),          # deal-level field in a regional formula
    ("price_cagr - area_ping", "county", "不能混入成交欄位"),
    ("price_cagr - rent_per_ping", "county", "單位不同"),             # % minus 元/坪/月
    ("price_cagr + price_wan_ping", "county", "單位不同"),            # % plus 萬元/坪
    ("price_cagr - gross_rental_yield", "district", "請用圖釘附近的小區域或縣市比較"),
])
def test_regional_formulas_refuse_wrong_grain_and_incompatible_units(x, scope, message):
    with pytest.raises(ValueError, match=message):
        ChartRequest(kind="scatter", x=x, y="price_wan_ping", scope=scope)


def test_regional_formula_dividing_by_zero_excludes_the_region_with_a_reason():
    groups = [sale("臺北市", "信義區", 2023, 100, 20), sale("臺北市", "信義區", 2025, 121, 20),
              sale("臺北市", "信義區", 2025, 0.1, 20, kind="rent")]
    result = build_regions({"kind": "scatter", "scope": "county", "x": "price_cagr",
                            "y": "price_wan_ping / (gross_rental_yield - gross_rental_yield)"}, *groups)
    assert result["rows"] == [] and result["n"] == 0
    assert result["excluded"] == [{"county": "臺北市", "town": "信義區", "reason": "分母為零"}]
    assert any("未列入散點" in warning for warning in result["warnings"])


def test_regional_formula_result_above_the_display_limit_is_refused():
    groups = [sale("臺北市", "信義區", 2023, 100, 20), sale("臺北市", "信義區", 2025, 121, 20),
              sale("臺北市", "信義區", 2025, 0.1, 20, kind="rent")]
    with pytest.raises(ValueError, match="超過顯示上限"):
        build_regions({"kind": "scatter", "scope": "county", "x": "price_cagr",
                       "y": "price_wan_ping * 1000000 * 1000000"}, *groups)


def test_nearby_investment_scatter_omits_thin_cells_without_district_substitution():
    req = {"kind": "scatter", "x": "price_cagr", "y": "gross_rental_yield"}
    result = build(req, years=(2023, 2025), months=60)
    assert result["n"] == 0 and result["scope"] == "nearby"
    assert result["excluded"][0]["reason"] == "insufficient_sample"
    assert result["excluded"][0]["label"] == "圖釘所在格"
    assert any("沒有可繪製的方格" in note for note in result["warnings"])


@pytest.mark.parametrize("analysis", ["total_hist", "age_price"])
def test_fixed_charts_keep_small_nearby_samples(analysis):
    from test_analysis_query import run
    result = run(analysis=analysis)
    assert result["chart"]["scope"] == "nearby"


# Hypothesis: histogram bookkeeping and formula parsing over random inputs.
TOTALS = st.lists(st.integers(1, 3000), min_size=1, max_size=30)
WIDTHS = st.sampled_from([250, 500, 1000])
FORMULA_PARTS = st.sampled_from(["total_wan", "area_ping", "price_wan_ping", "rent_per_ping", "rooms", "bogus", "(", ")",
                                 "+", "-", "*", "/", "**", "1", "2.5", "1e3", ";", "'", " "])


def histogram(totals, width, **extra):
    deals = [deal(i, "信義區", "highrise", RECENT, total, 50, 5.0) for i, total in enumerate(totals, 1)]
    return build({"kind": "hist", "x": "total_wan", "bin_width": width, "scope": "district", **extra},
                 data=book(deals, ()), located=points([]))


@settings(max_examples=60, deadline=None)
@given(TOTALS, WIDTHS)
def test_histogram_puts_every_deal_in_one_left_closed_bin(totals, width):
    result = histogram(totals, width)
    assert result["n"] == len(totals)
    assert {int(row["from"]) // width: row["n"] for row in result["rows"] if row["n"]} == dict(
        Counter(total // width for total in totals))
    assert all(row["to"] - row["from"] == width for row in result["rows"])


@settings(max_examples=60, deadline=None)
@given(TOTALS, WIDTHS)
def test_percent_bars_sum_to_one_hundred_within_rounding(totals, width):
    result = histogram(totals, width, percent=True)
    assert sum(row["y"] for row in result["rows"]) == pytest.approx(100, abs=0.05 * len(result["rows"]) + 1e-6)


def _constants(node):
    if node[0] == "num":
        yield node[1]
    elif node[0] == "bin":
        yield from _constants(node[2])
        yield from _constants(node[3])


@settings(max_examples=300, deadline=None)
@given(st.one_of(st.text(max_size=90), st.lists(FORMULA_PARTS, max_size=30).map("".join)))
def test_formula_parser_yields_only_trees_over_registered_fields_and_constants(text):
    try:
        node = parse_formula(text, NUMERIC)
    except ValueError:  # the only refusal the parser may raise
        return
    assert set(_fields_in(node)) <= set(NUMERIC)
    assert all(value <= MAX_CONSTANT for value in _constants(node))
