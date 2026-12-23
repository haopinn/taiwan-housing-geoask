"""統計與圖表｜屋型、總價分布、同區比較、屋齡與新成屋占比的答案和人工算好的一致；樣本不足時不給統計值，附上的 SQL 重跑會得到同樣筆數。

Acceptance tests for the remaining analyses: building types, totals, district comparison, age, new builds.
"""
import math
from collections import Counter
from contextlib import closing
from datetime import date

import pytest
from hypothesis import given, settings, strategies as st

from app.analysis_query import analyze, open_connection
from test_analysis_chat import LAT, LON, patch, section, talk
from test_analysis_query import PLACE, TODAY, X, Y, book, deal, points, query

RECENT, PREVIOUS = date(2026, 6, 1), date(2025, 6, 1)


def make(specs, located=None):
    """specs: (building_type, trade_date, total_wan, price, age). located: deal index -> metres east of the pin."""
    deals = [deal(i, "信義區", kind, day, total, price, age) for i, (kind, day, total, price, age) in enumerate(specs)]
    frame = points([("r1", str(i), X + metres, Y) for i, metres in (located or {}).items()])
    return book(deals, ()), frame


def run(specs, located=None, **changes):
    data, frame = make(specs, located)
    return analyze(data, frame, query(**changes), PLACE, TODAY)


def test_by_type_gives_box_numbers_and_withholds_thin_types():
    specs = [("apartment", RECENT, 1000, price, 30.0) for price in (10, 20, 30, 40, 50)]
    specs += [("midrise", RECENT, 1000, 70, 10.0)] * 4
    specs += [("highrise", RECENT, 1000, price, 5.0) for price in (100, 200, 300, 400, 500)]
    chart = run(specs, analysis="by_type")["chart"]
    assert chart["kind"] == "box" and chart["scope"] == "district" and "信義區" in chart["title"]
    assert [box["label"] for box in chart["boxes"]] == ["公寓", "華廈", "住宅大樓"]
    apartment, midrise, highrise = chart["boxes"]
    assert [apartment[k] for k in ("n", "p10", "p25", "median", "p75", "p90")] == [5, 14.0, 20.0, 30.0, 40.0, 46.0]
    assert midrise["n"] == 4 and midrise["median"] is None and midrise["p10"] is None
    assert highrise["median"] == 300.0
    only = run(specs, analysis="by_type", building_types=["highrise"])["chart"]
    assert [box["label"] for box in only["boxes"]] == ["住宅大樓"]


def test_total_histogram_bins_are_half_open_and_capped():
    specs = [("highrise", RECENT, total, 50, 5.0) for total in (499, 500, 999, 1000, 5000, 9000)]
    chart = run(specs, analysis="total_hist")["chart"]
    assert chart["kind"] == "hist" and chart["unit"] == "萬元"
    assert [(b["from"], b["to"]) for b in chart["bins"]][:2] == [(0, 500), (500, 1000)]
    assert [b["n"] for b in chart["bins"]] == [1, 2, 1, 0, 0, 0, 0, 0, 0, 0, 2]
    assert (chart["bins"][-1]["from"], chart["bins"][-1]["to"]) == (5000, None)


def test_district_comparison_uses_only_deals_with_coordinates_on_both_sides():
    near = [("highrise", RECENT, 1000, price, 5.0) for price in (60, 70, 80, 90, 100)]
    far = [("highrise", RECENT, 1000, price, 5.0) for price in (20, 30, 40, 50, 55)]
    unlocated = [("highrise", RECENT, 1000, 1000, 5.0)] * 5        # would drag the district median up if counted
    located = {**{i: 100 for i in range(5)}, **{i: 3000 for i in range(5, 10)}}
    result = run(near + far + unlocated, located, analysis="vs_district")
    assert result["vs_district"] == {"nearby": 80.0, "district": 57.5, "difference_pct": 39.1}
    chart = result["chart"]
    assert chart["kind"] == "bars" and [g["label"] for g in chart["groups"]] == ["全部", "公寓", "華廈", "住宅大樓"]
    assert [(b["scope"], b["n"], b["value"]) for b in chart["groups"][0]["bars"]] == [
        ("nearby", 5, 80.0), ("district", 10, 57.5)]
    assert chart["groups"][1]["bars"][0]["value"] is None
    assert "有座標" in chart["groups"][0]["bars"][1]["name"]
    thin = run(near[:4] + far, {i: 100 if i < 4 else 3000 for i in range(9)}, analysis="vs_district")
    # 20 30 40 50 55 60 70 80 90
    assert thin["vs_district"] == {"nearby": None, "district": 55.0, "difference_pct": None}


def test_age_and_price_correlation_and_stable_sample():
    result = run([("highrise", RECENT, 1000, 100 - age, float(age)) for age in range(20)],
                 {i: 10 for i in range(20)}, analysis="age_price")
    assert result["age_price"] == {"correlation": -1.0, "n": 20, "scope": "nearby"}
    assert result["chart"]["kind"] == "scatter" and [0.0, 100.0] in result["chart"]["points"]
    assert len(result["chart"]["points"]) == 20 and result["chart"]["x_label"] == "屋齡（年）"
    many = [("highrise", RECENT, 1000 + i, 50 + i % 7, float(i % 40)) for i in range(400)]
    first, second = (run(many, analysis="age_price")["chart"]["points"] for _ in range(2))
    assert first == second and len(first) == 300
    thin = run(many[:19], analysis="age_price")
    assert thin["age_price"] == {"correlation": None, "n": 19, "scope": "district"}


def period(day, old_n, old_price, new_n, new_price):
    return ([("highrise", day, 1000, old_price, 3.0)] * old_n) + ([("highrise", day, 1000, new_price, 2.0)] * new_n)


def breakdown(previous, recent):
    result = run(period(PREVIOUS, *previous) + period(RECENT, *recent), analysis="new_build", months=6)
    return result, result["new_build"]


def test_new_build_split_separates_mix_from_price_change():
    result, mix_only = breakdown((15, 50, 5, 100), (10, 50, 10, 100))
    assert mix_only == {"previous": {"n": 20, "mean": 62.5, "new_share": 0.25},
                        "recent": {"n": 20, "mean": 75.0, "new_share": 0.5},
                        "change": 12.5, "price_effect": 0.0, "mix_effect": 12.5}
    assert result["window"] == {"start": "2024-12-10", "end": "2026-12-10"} and result["window_months"] == 24
    assert result["chart"]["kind"] == "bars"
    assert [g["bars"][0]["value"] for g in result["chart"]["groups"]] == [12.5, 0.0, 12.5]
    _, price_only = breakdown((15, 50, 5, 100), (15, 55, 5, 110))
    assert (price_only["change"], price_only["price_effect"], price_only["mix_effect"]) == (6.3, 6.3, 0.0)
    _, appeared = breakdown((20, 50, 0, 0), (10, 50, 10, 100))   # no new builds before: all of it is mix
    assert (appeared["change"], appeared["price_effect"], appeared["mix_effect"]) == (25.0, 0.0, 25.0)


def test_new_build_is_withheld_when_either_year_is_thin():
    result, thin = breakdown((15, 50, 4, 100), (10, 50, 10, 100))
    assert thin["previous"]["n"] == 19 and thin["change"] is None and thin["mix_effect"] is None
    assert result["chart"] == {"kind": "none"}


@pytest.mark.parametrize("analysis", ["by_type", "total_hist", "vs_district", "age_price", "new_build"])
def test_every_analysis_survives_no_deals_and_replays_its_sql(analysis):
    empty = run([("highrise", date(2010, 1, 1), 1000, 50, 5.0)], analysis=analysis)
    assert empty["scopes"]["district"]["n"] == 0 and empty["chart"] == {"kind": "none"}
    data, frame = make([("highrise", RECENT, 1000, 50, 5.0)] * 30)
    result = analyze(data, frame, query(analysis=analysis), PLACE, TODAY)
    assert result["sql"][0]["name"] == "summary" and len(result["sql"]) >= 2
    with closing(open_connection(data, frame)) as con:
        for entry in result["sql"]:
            con.execute(entry["sql"], entry["params"]).fetchall()


def answer(specs, located=None, **changes):
    data, frame = make(specs, located)

    def run_query(q, longitude, latitude, today):
        place = {"county": "臺北市", "town": "信義區", "longitude": longitude, "latitude": latitude,
                 "x": X, "y": Y, "radius_m": q["radius_m"]}
        return {**analyze(data, frame, q, PLACE, today), "releases": 1, "captured_on": None,
                "points_checked_at": None, "place": place}

    chat, _ = talk(patch(**changes), query=run_query)
    return chat.ask(None, "？", LON, LAT)


def test_answers_state_the_finding_and_its_limits():
    mixed = [("apartment", RECENT, 1000, 40, 30.0)] * 5 + [("highrise", RECENT, 2000, 80, 5.0)] * 5
    text = answer(mixed, analysis="by_type")["answer"]
    assert "公寓 40" in text and "住宅大樓 80" in text and "華廈 樣本不足" in text
    assert "1,500 萬元" in answer(mixed, analysis="total_hist")["answer"]     # median total
    near = [("highrise", RECENT, 1000, price, 5.0) for price in (60, 70, 80, 90, 100)]
    far = [("highrise", RECENT, 1000, price, 5.0) for price in (20, 30, 40, 50, 55)]
    located = {i: 100 if i < 5 else 3000 for i in range(10)}
    text = answer(near + far, located, analysis="vs_district")["answer"]
    assert "高 39.1%" in text and "有座標" in text
    cheaper = {i: 3000 if i < 5 else 100 for i in range(10)}
    assert "低 " in answer(near + far, cheaper, analysis="vs_district")["answer"]
    text = answer([("highrise", RECENT, 1000, 100 - age, float(age)) for age in range(20)], analysis="age_price")["answer"]
    assert "-1" in text and "越低" in text and "不代表因果" in text
    reply = answer(period(PREVIOUS, 15, 50, 5, 100) + period(RECENT, 10, 50, 10, 100), analysis="new_build")
    assert "新成屋" in reply["answer"] and "12.5" in reply["answer"] and "主要來自新成屋占比" in reply["answer"]
    assert "另有 0 筆預售屋另計；0 筆缺完工年月，未納入屋齡分析。" in reply["answer"] and "推測" not in reply["answer"]
    values = {i["label"]: i["value"] for i in section(reply, "Applied Filters")["items"]}
    assert values["期間"] == "近 24 個月"
    reply = answer(period(PREVIOUS, 15, 50, 5, 100) + period(RECENT, 15, 55, 5, 110), analysis="new_build")
    assert "主要不是來自新成屋占比" in reply["answer"]
    reply = answer(period(PREVIOUS, 15, 55, 5, 110) + period(RECENT, 15, 50, 5, 100), analysis="new_build")
    assert "沒有上漲" in reply["answer"]


def test_only_the_filters_an_analysis_uses_are_listed():
    chat, _ = talk(patch(analysis="budget", budget_wan=1500), patch(analysis="summary"))
    first = chat.ask(None, "1,500 萬", LON, LAT)
    second = chat.ask(first["thread_id"], "房價如何", LON, LAT)
    labels = [[i["label"] for i in section(r, "Applied Filters")["items"]] for r in (first, second)]
    assert "預算" in labels[0] and "預算" not in labels[1]
    assert second["query"]["budget_wan"] == 1500      # still remembered, just not applied


def test_large_counts_have_thousands_separators():
    reply = answer([("highrise", RECENT, 1000, 50, 5.0)] * 1200, analysis="summary")
    assert "1,200 筆" in reply["answer"]
    assert {i["label"]: i["value"] for i in section(reply, "Sample Size")["items"]}["臺北市信義區"] == "1,200 筆"


def test_presale_is_explained_in_the_answer_and_the_evidence():
    homes = period(PREVIOUS, 15, 50, 5, 100) + period(RECENT, 10, 50, 10, 100)
    deals = [deal(i, "信義區", *spec) for i, spec in enumerate(homes)]
    deals += [deal(100 + i, "信義區", "highrise", RECENT, 2000, 90, None, "presale") for i in range(1200)]
    deals += [deal(5000 + i, "信義區", "highrise", RECENT, 1000, 50, None) for i in range(3)]
    data = book(deals, ())

    def run_query(q, longitude, latitude, today):
        place = {"county": "臺北市", "town": "信義區", "longitude": longitude, "latitude": latitude, "x": X, "y": Y,
                 "radius_m": q["radius_m"]}
        return {**analyze(data, points([]), q, PLACE, today), "releases": 1, "captured_on": None,
                "points_checked_at": None, "place": place}

    chat, _ = talk(patch(analysis="new_build"), patch(analysis="trend"), query=run_query)
    first = chat.ask(None, "？", LON, LAT)
    assert "另有 1,200 筆預售屋另計；3 筆缺完工年月，未納入屋齡分析。" in first["answer"]
    sample = {i["label"]: i["value"] for i in section(first, "Sample Size")["items"]}
    assert sample["行政區預售屋（另計）"] == "1,200 筆" and sample["缺完工年月"] == "3 筆"
    assert sample["非一般交易（未納入）"] == "0 筆"
    second = chat.ask(first["thread_id"], "走勢", LON, LAT)
    assert "臺北市信義區預售屋" in second["answer"] and "預售屋按簽約日計。" in second["answer"]
    quiet = answer([("highrise", RECENT, 1000, 50, 5.0)] * 30, analysis="trend")
    assert "預售屋" not in quiet["answer"]


# Totals on and around the 500 bin edges, the 5000 cap, and large values.
TOTALS = st.one_of(
    st.integers(min_value=0, max_value=12_000),
    st.integers(min_value=0, max_value=30).map(lambda k: 500 * k),
    st.builds(lambda k, gap: 500 * k + gap, st.integers(min_value=1, max_value=30), st.sampled_from([-1.0, -0.001, 0.0])),
    st.sampled_from([4999, 5000, 5000.5, 5499.5, 10**6, 10**9]),
)


@settings(deadline=None, max_examples=40)
@given(totals=st.lists(TOTALS, min_size=1, max_size=40), located=st.booleans())
def test_any_totals_fill_half_open_capped_bins(totals, located):
    specs = [("highrise", RECENT, total, 50, 5.0) for total in totals]
    chart = run(specs, {i: 100 for i in range(len(totals))} if located else None, analysis="total_hist")["chart"]
    assert chart["kind"] == "hist" and chart["scope"] == ("nearby" if located else "district")
    expected = Counter(min(math.floor(total / 500), 10) for total in totals)
    bins = chart["bins"]
    assert [b["n"] for b in bins] == [expected[i] for i in range(11)]
    assert sum(b["n"] for b in bins) == len(totals)
    assert [(b["from"], b["to"]) for b in bins] == [(500 * i, 500 * (i + 1) if i < 10 else None) for i in range(11)]


# budget needs budget_wan, estimate needs area and age, chart needs a spec: these are left out.
ANSWERS_WITHOUT_INPUTS = ["summary", "trend", "by_type", "total_hist", "vs_district", "age_price", "new_build"]
TYPE_OF_LABEL = {"公寓": "apartment", "華廈": "midrise", "住宅大樓": "highrise"}
SPECS = st.tuples(
    st.sampled_from(["apartment", "midrise", "highrise"]),
    st.sampled_from([RECENT, PREVIOUS, date(2025, 12, 9), date(2025, 12, 10), date(2026, 12, 1), date(2024, 1, 1)]),
    TOTALS,
    st.integers(min_value=10, max_value=200).map(float),
    st.one_of(st.none(), st.sampled_from([0.0, 2.0, 2.5, 5.0]), st.floats(min_value=0, max_value=60, allow_nan=False)),
)
# Metres from the pin; 1000 is the radius edge (inclusive).
METRES = st.one_of(st.none(), st.sampled_from([0, 500, 999, 1000, 1001]), st.integers(min_value=0, max_value=3000))
SPLIT = date(2025, 12, 10)  # new_build's previous/recent split: TODAY minus 12 months


def window_start(analysis: str) -> date:
    years = 2 if analysis == "new_build" else 1  # new_build always looks back 24 months
    return date(TODAY.year - years, TODAY.month, TODAY.day)


def assert_replay_matches(result, name, rows, expect):
    """Each replayed SQL entry must give the counts the result displays; `expect` holds independent counts."""
    chart = result["chart"]
    if name == "summary":
        assert {scope: n for scope, n, *_ in rows} == expect["n"]
        assert {scope: result["scopes"][scope]["n"] for scope in expect["n"]} == expect["n"]
    elif name == "presale":
        assert all(n == 0 for _scope, n, *_ in rows)
        assert all(result["presale"][scope]["n"] == n for scope, n, *_ in rows)
        assert result["missing_age"] == rows[0][3] == expect["missing_age"]
        assert result["excluded"] == rows[0][4] == 0
    elif name == "trend" and chart["kind"] == "line":
        found = {(scope, label): n for scope, label, n, _median in rows}
        for series in chart["series"]:
            if series["scope"] != "presale":
                assert series["n"] == [found.get((series["scope"], q), 0) for q in chart["x"]]
    elif name == "trend_presale" and chart["kind"] == "line":
        found = {label: n for label, n, _median in rows}
        for series in chart["series"]:
            if series["scope"] == "presale":
                assert series["n"] == [found.get(q, 0) for q in chart["x"]]
    elif name == "by_type" and chart["kind"] == "box":
        found = {(scope, building_type): n for scope, building_type, n, *_ in rows}
        for box in chart["boxes"]:
            assert box["n"] == found.get((chart["scope"], TYPE_OF_LABEL[box["label"]]), 0)
    elif name == "total_hist" and chart["kind"] == "hist":
        found = {int(bin_): n for scope, bin_, n in rows if scope == chart["scope"]}
        assert [b["n"] for b in chart["bins"]] == [found.get(i, 0) for i in range(11)]
    elif name == "vs_district" and chart["kind"] == "bars":
        bars = chart["groups"][0]["bars"]
        assert (bars[0]["n"], bars[1]["n"]) == (rows[0][0], rows[0][1])
    elif name == "vs_district_by_type" and chart["kind"] == "bars":
        found = {building_type: (nearby_n, district_n) for building_type, nearby_n, district_n, *_ in rows}
        for group in chart["groups"][1:]:
            bars = group["bars"]
            assert (bars[0]["n"], bars[1]["n"]) == found.get(TYPE_OF_LABEL[group["label"]], (0, 0))
    elif name == "age_price":
        assert result["age_price"]["n"] == rows[0][0]
    elif name == "age_points" and chart["kind"] == "scatter":
        assert [list(row) for row in rows] == chart["points"]
    elif name == "new_build":
        shown = (result["new_build"]["previous"]["n"], result["new_build"]["recent"]["n"])
        assert shown == (rows[0][0], rows[0][1]) == (expect["prev_n"], expect["recent_n"])


@settings(deadline=None, max_examples=40)
@given(pairs=st.lists(st.tuples(SPECS, METRES), min_size=1, max_size=30))
def test_every_analysis_replays_its_sql_for_any_book(pairs):
    specs = [spec for spec, _metres in pairs]
    located = {i: metres for i, (_spec, metres) in enumerate(pairs) if metres is not None}
    data, frame = make(specs, located)
    for analysis in ANSWERS_WITHOUT_INPUTS:
        result = analyze(data, frame, query(analysis=analysis), PLACE, TODAY)
        start = window_start(analysis)
        inside = [i for i, spec in enumerate(specs) if start <= spec[1] <= TODAY]
        expect = {
            "n": {"nearby": sum(1 for i in inside if i in located and located[i] <= 1000), "district": len(inside)},
            "missing_age": sum(1 for i in inside if specs[i][4] is None),
            "prev_n": sum(1 for i in inside if specs[i][1] < SPLIT and specs[i][4] is not None),
            "recent_n": sum(1 for i in inside if specs[i][1] >= SPLIT and specs[i][4] is not None),
        }
        with closing(open_connection(data, frame)) as con:
            for entry in result["sql"]:
                rows = con.execute(entry["sql"], entry["params"]).fetchall()
                assert_replay_matches(result, entry["name"], rows, expect)
