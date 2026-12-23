"""問答｜追問只改圖表被提到的部分，其他還適用的設定保留；做不出來的圖會說明原因，並保留上一張圖的設定。

Multi-turn chart regression tests for the pin chat: create_chart runs inside analyze on the same connection.
"""
import re

import pytest
from hypothesis import settings, stateful, strategies as st

from app.charts import ChartRequest
from app.analysis_chat import (HIST_DROPS, SCATTER_DROPS, ChartPatch, DEFAULT_QUERY, Patch, chart_answer, chart_problem,
                               evidence, merge, merge_chart)
from test_analysis_chat import LAT, LON, MONTHS, PINS, QUESTION, ChatMachine, patch, section, talk

LINE = {"kind": "line", "x": "time", "y": "price_wan_ping", "scope": "district"}


def nodes(reply):
    return [step["node"] for step in section(reply, "Execution Trace")["steps"]]


def test_year_chart_then_one_year_follow_up_is_quarterly():
    chat, _ = talk(patch(analysis="chart", chart=LINE, months=60), patch(months=12))
    first = chat.ask(None, "畫年度單價走勢", LON, LAT)
    assert first["chart"]["grain"] == "year"
    assert nodes(first) == ["interpret", "merge", "create_chart", "respond"]
    second = chat.ask(first["thread_id"], "改近一年", LON, LAT)
    assert second["chart"]["grain"] == "quarter" and second["status"] == "answered"
    assert second["query"]["chart"] == first["query"]["chart"]      # the follow-up keeps the spec
    assert second["changed"] == ["months"]


def test_chart_type_switch_keeps_the_other_fields():
    chat, _ = talk(patch(analysis="chart", chart=LINE, months=60),
                   patch(chart={"kind": "bars", "x": "building_type"}))
    first = chat.ask(None, "畫年度單價走勢", LON, LAT)
    second = chat.ask(first["thread_id"], "改成各屋型的長條圖", LON, LAT)
    assert second["status"] == "answered" and second["chart"]["kind"] == "bars"
    assert second["chart"]["x_label"] == "屋型"
    assert second["query"]["chart"] == {"kind": "bars", "x": "building_type", "y": "price_wan_ping", "scope": "district"}
    assert set(second["changed"]) == {"chart"}


def test_histogram_follow_up_answers_without_a_line_chart():
    chat, _ = talk(patch(analysis="chart", chart=LINE, months=60),
                   patch(chart={"kind": "hist", "x": "total_wan", "scope": "district"}))
    first = chat.ask(None, "畫年度單價走勢", LON, LAT)
    second = chat.ask(first["thread_id"], "改成總價直方圖", LON, LAT)
    assert second["status"] == "answered" and second["chart"]["kind"] == "hist"
    assert second["chart"]["bin_width"] == 500.0


def test_invalid_chart_is_refused_and_the_previous_good_state_stays():
    chat, _ = talk(patch(analysis="chart", chart=LINE, months=60),
                   patch(chart={"x": "age_years"}),        # line charts need x=time
                   patch(months=24))
    first = chat.ask(None, "畫年度單價走勢", LON, LAT)
    refused = chat.ask(first["thread_id"], "折線圖的 x 改成屋齡", LON, LAT)
    assert refused["status"] == "clarify" and refused["chart"] == {"kind": "none"}
    assert "折線圖的 x 必須是 time" in refused["answer"] and "上一張圖維持不變" in refused["answer"]
    assert refused["query"] == first["query"] and refused["changed"] == []
    assert refused["turn"] == first["turn"] + 1 and refused["scopes"] is None
    assert section(refused, "Generated SQL")["sql"] == []
    assert nodes(refused) == ["interpret", "merge", "create_chart", "respond"]
    after = chat.ask(first["thread_id"], "改兩年", LON, LAT)
    assert after["status"] == "answered" and after["query"] == {**first["query"], "months": 24}


def test_regional_comparison_without_complete_years_is_refused():
    county = {"kind": "scatter", "x": "price_wan_ping", "y": "rent_per_ping", "scope": "county"}
    chat, _ = talk(patch(analysis="chart", chart=county))
    reply = chat.ask(None, "比較縣市單價與租金", LON, LAT)
    assert reply["status"] == "clarify" and reply["chart"] == {"kind": "none"}
    assert "完整年份不足" in reply["answer"]


def test_regional_comparison_is_resale_only():
    county = {"kind": "scatter", "x": "price_wan_ping", "y": "rent_per_ping", "scope": "county"}
    chat, _ = talk(patch(analysis="chart", kind="rent", chart=county))
    reply = chat.ask(None, "租金的縣市比較", LON, LAT)
    assert reply["status"] == "clarify" and "只支援成屋" in reply["answer"]


def test_forecast_chart_is_refused_as_unsupported():
    chat, _ = talk(patch(intent="unsupported", reason="forecast"))
    reply = chat.ask(None, "畫未來三年的預測單價", LON, LAT)
    assert reply["status"] == "unsupported" and reply["chart"] == {"kind": "none"}
    assert "不預測未來價格" in reply["answer"]


def test_chart_evidence_keeps_scope_and_logs_revision_privately(caplog):
    caplog.set_level("INFO", logger="uvicorn.error")
    chat, _ = talk(patch(analysis="chart", chart=LINE, months=60))
    reply = chat.ask(None, "畫年度單價走勢", LON, LAT)
    log = next(record.getMessage() for record in caplog.records if "chart_revision=" in record.getMessage())
    assert re.search(r"turn=1 chart=line scope=district chart_revision=[0-9a-f]{12}$", log)
    assert not any(value in log for value in ("畫年度單價走勢", reply["thread_id"], str(LON), str(LAT)))
    assert "revision" not in reply["chart"] and "圖表版本" not in reply["answer"]
    scope = {item["label"]: item["value"] for item in section(reply, "Spatial Scope")["items"]}
    assert scope["圖表範圍"] == reply["chart"]["scope_label"] and "圖釘" not in scope
    assert scope["半徑"] == "不適用（範圍不是圖釘周圍）"
    freshness = {item["label"]: item["value"] for item in section(reply, "Data Freshness")["items"]}
    assert "圖表版本" not in freshness
    assert any(entry["name"] == "time" for entry in section(reply, "Generated SQL")["sql"])


def test_chart_fields_match_the_tool_request():
    assert set(ChartPatch.model_fields) == set(ChartRequest.model_fields)
    assert "chart" in DEFAULT_QUERY and "chart" in Patch.model_fields


def test_chart_problem_drops_the_pydantic_wrapper():
    with pytest.raises(ValueError) as caught:
        ChartRequest.model_validate({"kind": "line", "x": "time", "y": "foo"})  # unknown field in a formula
    text = chart_problem(caught.value)
    assert text.startswith("公式不能使用「foo」") and "Value error" not in text


def test_partial_chart_patch_leaves_other_fields_unset():
    assert ChartPatch(x="time").model_dump(exclude_none=True) == {"x": "time"}


def test_line_to_histogram_drops_inherited_value_axis_and_grain():
    old = {"kind": "line", "x": "time", "y": "price_wan_ping", "scope": "district", "grain": "year", "color": "county"}
    assert merge_chart(old, {"kind": "hist", "x": "total_wan"}) == {"kind": "hist", "x": "total_wan", "scope": "district"}


def test_line_to_bars_on_building_type_keeps_y_and_drops_grain():
    old = {"kind": "line", "x": "time", "y": "price_wan_ping", "scope": "district", "grain": "year"}
    assert merge_chart(old, {"kind": "bars", "x": "building_type"}) == \
        {"kind": "bars", "x": "building_type", "y": "price_wan_ping", "scope": "district"}


def test_count_stat_drops_inherited_y_but_keeps_a_named_one():
    old = {"kind": "bars", "x": "town", "y": "price_wan_ping", "scope": "district"}
    assert merge_chart(old, {"stat": "count"}) == {"kind": "bars", "x": "town", "scope": "district", "stat": "count"}
    assert merge_chart(old, {"stat": "count", "y": "total_wan"})["y"] == "total_wan"


def test_user_named_invalid_field_is_kept_for_refusal():
    old = {"kind": "line", "x": "time", "y": "price_wan_ping", "scope": "district", "grain": "year"}
    assert merge_chart(old, {"x": "age_years"})["x"] == "age_years"


def test_leaving_the_chart_analysis_clears_the_saved_chart():
    chart_query = {**DEFAULT_QUERY, "analysis": "chart", "chart": {"kind": "line", "x": "time", "y": "price_wan_ping"}}
    current, changed = merge(chart_query, patch(analysis="summary"))
    assert current["chart"] is None and "chart" in changed


def test_switching_chart_kind_drops_only_inherited_fields_the_new_kind_cannot_use():
    line = {"kind": "line", "x": "time", "y": "price_wan_ping", "scope": "nearby", "grain": "year", "stat": "mean", "color": "scope"}
    assert merge_chart(line, {"kind": "scatter", "x": "age_years", "y": "price_wan_ping"}) == \
        {"kind": "scatter", "x": "age_years", "y": "price_wan_ping", "scope": "nearby"}
    hist = {"kind": "hist", "x": "total_wan", "scope": "nearby", "bin_width": 500, "percent": True}
    assert merge_chart(hist, {"kind": "bars", "x": "building_type", "y": "price_wan_ping"}) == \
        {"kind": "bars", "x": "building_type", "y": "price_wan_ping", "scope": "nearby"}


def test_color_none_removes_the_saved_color_and_is_never_passed_on():
    assert ChartPatch(color="none").model_dump(exclude_none=True) == {"color": "none"}
    line = {"kind": "line", "x": "time", "y": "price_wan_ping", "scope": "nearby", "grain": "year", "color": "scope"}
    assert merge_chart(line, {"color": "none"}) == {"kind": "line", "x": "time", "y": "price_wan_ping", "scope": "nearby", "grain": "year"}


def test_leaving_a_regional_scope_drops_its_area_fields_and_scope():
    area = {"kind": "scatter", "x": "price_cagr", "y": "gross_rental_yield", "scope": "county"}
    assert merge_chart(area, {"scope": "district"}) == {"kind": "scatter", "scope": "district"}
    assert merge_chart(area, {"kind": "hist", "x": "total_wan"}) == {"kind": "hist", "x": "total_wan"}
    assert merge_chart(area, {"scope": "nearby", "kind": "scatter", "x": "price_cagr"})["x"] == "price_cagr"  # named: kept


REGIONAL = {**DEFAULT_QUERY, "analysis": "chart",
            "chart": {"kind": "scatter", "x": "price_cagr", "y": "gross_rental_yield", "scope": "county"}}


def chart_result(chart: dict) -> dict:
    scopes = {"nearby": {"label": "圖釘周圍 1 公里", "n": 9, "flag": None, "median": None},
              "district": {"label": "臺北市信義區", "n": 7, "flag": None, "median": None}}
    return {"analysis": "chart", "releases": 16, "captured_on": "2026-12-01", "points_checked_at": "2026-12-10",
            "latest_trade_date": "2026-11-30", "window_months": 60, "coverage": None, "missing_age": 0, "excluded": 0,
            "place": {"county": "臺北市", "town": "信義區", "latitude": 25.03, "longitude": 121.56},
            "scopes": scopes, "presale": {"district": {"n": 0}}, "sql": [], "chart": chart}


def evidence_of(query: dict, result: dict) -> dict:
    state = {"current": query, "result": result, "changed": [], "touched": [], "patch": patch(analysis="chart").model_dump()}
    return {section_["title"]: section_ for section_ in evidence(state, [])}


def items_of(sections: dict, title: str) -> dict:
    return {item["label"]: item["value"] for item in sections[title]["items"]}


def test_regional_evidence_has_no_coordinate_source():
    chart = {"kind": "scatter", "scope": "county", "scope_label": "臺北市", "n": 1, "missing": 0, "estimate": True,
             "rows": [{"x": 3.2, "y": 4.1, "n": 1, "color": None}], "x_label": "成交單價中位數（期末年）", "y_label": "年化房價增幅",
             "x_unit": "萬元/坪", "y_unit": "%", "title": "臺北市：成交單價中位數（期末年） 與 年化房價增幅（估計值）",
             "warnings": [], "sql": [], "grain": None, "bin_width": None, "percent": False,
             "window": {"start_year": 2022, "end_year": 2025}, "revision": "rev-1"}
    sections = evidence_of(REGIONAL, chart_result(chart))
    sources = items_of(sections, "Data Sources & Tables")
    assert sources["市場"] == "成屋與整戶租賃" and "座標來源" not in sources
    assert "座標最後更新" not in items_of(sections, "Data Freshness")
    spatial = items_of(sections, "Spatial Scope")
    assert spatial["圖表範圍"] == "臺北市" and "選取圖釘" not in spatial
    filters = {item["label"]: item["origin"] for item in sections["Applied Filters"]["items"]}
    assert filters["有效年度"] == "分析規則"


def test_scope_comparison_names_both_scopes_even_when_asked_for_district():
    chart = {"kind": "bars", "scope": "district", "scope_label": "臺北市信義區", "n": None, "missing": None, "estimate": False,
             "rows": [{"x": "圖釘周圍 1 公里", "y": 10.0, "n": 5, "color": None},
                      {"x": "臺北市信義區（有座標）", "y": 9.0, "n": 4, "color": None}],
             "x_label": "範圍", "y_label": "成交單價中位數", "x_unit": "", "y_unit": "萬元/坪",
             "title": "圖釘周圍 1 公里 與 臺北市信義區（有座標）：各範圍的中位數", "warnings": [], "sql": [],
             "grain": None, "bin_width": None, "percent": False, "stat": "median",
             "window": {"start": "2022-12-13", "end": "2026-12-13", "months": 48}, "revision": "rev-2"}
    query = {**DEFAULT_QUERY, "analysis": "chart", "chart": {"kind": "bars", "x": "scope", "y": "price_wan_ping", "scope": "district"}}
    result = chart_result(chart)
    assert "圖釘周圍 1 公里 與 臺北市信義區（有座標）" in chart_answer(result, query)
    spatial = items_of(evidence_of(query, result), "Spatial Scope")
    assert spatial["圖表範圍"] == "圖釘周圍 1 公里 與 臺北市信義區（有座標）" and spatial["選取圖釘"]


@pytest.mark.parametrize("spec", [
    {"kind": "line", "x": "time", "y": "price_wan_ping"},
    {"kind": "bars", "x": "building_type", "stat": "count"},
    {"kind": "hist", "x": "total_wan"},
    {"kind": "scatter", "x": "area_ping", "y": "total_wan"},
])
def test_unspecified_chart_scope_stays_within_pin_even_for_thin_samples(spec):
    chat, _ = talk(patch(analysis="chart", chart=spec, months=12), patch(radius_m=500))
    first = chat.ask(None, "畫圖", LON, LAT)
    second = chat.ask(first["thread_id"], "縮小到五百公尺", LON, LAT)
    for reply, count, radius in [(first, 3, "1 公里"), (second, 2, "500 公尺")]:
        chart = reply["chart"]
        assert chart["scope"] == "nearby" and chart["n"] == count
        assert radius in chart["scope_label"] and radius in reply["answer"]


def test_radius_after_county_comparison_keeps_metrics_and_uses_local_grid(monkeypatch):
    from datetime import date
    from app import analysis_query, chart_regions
    from test_analysis_query import PLACE, X, Y, book, deal, points

    rows, located = [], []
    for distance in (10, 750):
        for year, price, market in [(2023, 100, "resale"), (2025, 121, "resale"), (2025, 0.1, "rent")]:
            for _ in range(20):
                i = len(rows) + 1
                rows.append(deal(i, "大安區", "highrise", date(year, 2, 1), 30 * price, price, market=market))
                located.append(("r1", str(i), X + distance, Y))
    data = book(rows, ())
    monkeypatch.setattr(analysis_query, "locate_pin", lambda *_: PLACE)
    monkeypatch.setattr(analysis_query.LiveAnalysis, "_points", lambda *_: (points(located), None))
    monkeypatch.setattr(analysis_query.LiveAnalysis, "_book", lambda *_: data)
    monkeypatch.setattr(chart_regions, "complete_years", lambda *_: (2023, 2025))
    live = analysis_query.LiveAnalysis(None, None)
    spec = {**REGIONAL["chart"], "color": "county"}
    chat, _ = talk(patch(analysis="chart", chart=spec), patch(radius_m=1000), patch(radius_m=500), query=live)
    district = chat.ask(None, "本縣市各區分色", LON, LAT)
    assert district["chart"]["n"] == 1 and district["chart"]["scope"] == "county"
    nearby = chat.ask(district["thread_id"], "改看一公里", LON, LAT)
    assert nearby["chart"]["n"] == 2 and "方格" in nearby["answer"]
    assert "color" not in nearby["query"]["chart"]
    assert all(r["x"] == pytest.approx(10) and r["y"] == pytest.approx(120 / 121) for r in nearby["chart"]["rows"])
    assert section(nearby, "Generated SQL")["sql"][0]["name"] == "grid_deals"
    sections = {s["title"]: s for s in nearby["evidence"]}
    sources = items_of(sections, "Data Sources & Tables")
    assert sources["市場"] == "成屋與整戶租賃" and sources["座標來源"] == "MOA 門牌定位"
    assert items_of(sections, "Spatial Scope")["半徑"] == "1 公里"
    smaller = chat.ask(nearby["thread_id"], "再縮小到五百公尺", LON, LAT)
    assert smaller["chart"]["n"] == 1 and smaller["chart"]["rows"][0]["selected"]


LINE_Y = ["price_wan_ping", "total_wan"]
LINE_COLORS = ["building_type", "county", "town", "scope", "none"]
BAR_AXES = ["building_type", "town", "time", "scope"]
HIST_AXES = ["total_wan", "age_years", "area_ping", "rooms"]  # each has a default bin width
SCATTER_AXES = ["area_ping", "total_wan", "price_wan_ping", "age_years"]
STATS = ["median", "mean", "p25", "p75"]  # not count: it drops y, which the model does not track
GRAINS = ["year", "quarter", "auto"]
SCOPES = ["nearby", "district"]  # county and mainland need the regional fields, which these rules leave out
BIN_WIDTHS = [500, 1000]
# Each is refused by ChartRequest whatever the thread inherited: a line or bars chart needs a time or category x,
# a histogram and a scatter need numeric axes.
INVALID_CHARTS = [{"kind": "line", "x": x, "y": "price_wan_ping"}
                  for x in ("age_years", "total_wan", "area_ping", "rooms", "building_type", "town", "scope")] + [
    {"kind": "bars", "x": "age_years", "y": "price_wan_ping"},
    {"kind": "hist", "x": "time"},
    {"kind": "scatter", "x": "time", "y": "price_wan_ping"},
]


def optional(options):
    return st.one_of(st.none(), st.sampled_from(options))


def without_none(**fields):
    return {k: v for k, v in fields.items() if v is not None}


def line_spec(y, stat, grain, color, scope):
    return without_none(kind="line", x="time", y=y, stat=stat, grain=grain, color=color, scope=scope)


def bars_spec(x, y, stat, grain, scope):
    # color is always "none": x=scope cannot be colored, and an inherited color would make that chart invalid
    return without_none(kind="bars", x=x, y=y, color="none", stat=stat, scope=scope,
                        grain=grain if x == "time" else None)  # grain is only valid on a time axis


def hist_spec(x, bin_width, percent, scope):
    return without_none(kind="hist", x=x, bin_width=bin_width, percent=percent, scope=scope)


def scatter_spec(x, y, color, scope):
    return without_none(kind="scatter", x=x, y=y, color=color, scope=scope)


# Full chart specs name every field their kind needs, so they are valid whatever the thread inherited.
FULL_CHARTS = st.one_of(
    st.builds(line_spec, st.sampled_from(LINE_Y), optional(STATS), optional(GRAINS), optional(LINE_COLORS),
              optional(SCOPES)),
    st.builds(bars_spec, st.sampled_from(BAR_AXES), st.sampled_from(LINE_Y), optional(STATS), optional(GRAINS),
              optional(SCOPES)),
    st.builds(hist_spec, st.sampled_from(HIST_AXES), optional(BIN_WIDTHS), optional([True, False]), optional(SCOPES)),
    st.builds(scatter_spec, st.sampled_from(SCATTER_AXES), st.sampled_from(SCATTER_AXES),
              st.sampled_from(["none", "building_type", "county", "town"]), optional(SCOPES)),
)


def partial_specs(saved: dict) -> list[dict]:
    """Chart fields that keep the saved kind. Each one is valid on the saved chart."""
    specs = [{"scope": s} for s in SCOPES]
    kind = saved["kind"]
    if kind == "line":
        specs += [{"y": y} for y in LINE_Y] + [{"stat": s} for s in STATS] + [{"grain": g} for g in GRAINS]
        specs += [{"color": c} for c in LINE_COLORS]
    elif kind == "bars":
        specs += [{"x": x} for x in BAR_AXES] + [{"y": y} for y in LINE_Y] + [{"stat": s} for s in STATS]
        if saved.get("x") == "time":  # grain is refused on a category axis
            specs += [{"grain": g} for g in GRAINS]
    elif kind == "hist":
        specs += [{"x": x} for x in HIST_AXES] + [{"bin_width": w} for w in BIN_WIDTHS]
        specs += [{"percent": True}, {"percent": False}]
    else:  # scatter
        specs += [{"x": x} for x in SCATTER_AXES] + [{"y": y} for y in SCATTER_AXES]
        specs += [{"color": c} for c in ("none", "building_type", "county", "town")]
    return specs


def with_chart(step: Patch, chart: dict | None) -> Patch:
    return step if chart is None else step.model_copy(update={"chart": ChartPatch(**chart)})


def expected_chart(old: dict, named: dict) -> dict:
    """The chart after a turn that names `named`: inherited fields minus the kind-switch drops, named fields laid over."""
    removed = {"color"} if named.get("color") == "none" else set()  # "none" removes the saved color
    new = {k: v for k, v in named.items() if k not in removed}
    inherited = {k: v for k, v in old.items() if k not in new and k not in removed}
    kind = new.get("kind", old.get("kind"))
    drops: set[str] = set()
    if kind != old.get("kind"):
        if kind == "hist":
            drops |= set(HIST_DROPS)
        if kind == "scatter":
            drops |= set(SCATTER_DROPS)
        if old.get("kind") == "hist":  # leaving a histogram
            drops |= {"bin_width", "percent"}
        if old.get("kind") == "line" and inherited.get("color") == "scope":  # scope colors belong to a line
            drops.add("color")
    merged = {**{k: v for k, v in inherited.items() if k not in drops}, **new}
    if "grain" not in new and merged.get("x") != "time":  # grain only applies to a time axis
        merged.pop("grain", None)
    return merged


class ChartMachine(ChatMachine):
    """Chart turns on the pin chat. The model also tracks the chart field and the rules that act on it."""

    def fields(self, analysis, chart=None):
        if chart is None:
            return super().fields(analysis)
        return st.builds(with_chart, super().fields(analysis), chart)

    def expected_query(self, query, step):
        expected = super().expected_query(query, step)
        if expected["analysis"] != "chart":  # a saved chart is cleared when the analysis moves elsewhere
            expected["chart"] = None
            return expected
        named = {} if step.chart is None else step.chart.model_dump(exclude_none=True)
        if step.radius_m is not None:  # a named radius moves the chart to nearby, even when the value is unchanged
            named = {"scope": "nearby", **named}
        if named:
            expected["chart"] = expected_chart(query["chart"] or {}, named)
        return expected

    @stateful.rule(thread=ChatMachine.threads, data=st.data())
    def chart_turn(self, thread, data):
        known = self.model.get(thread)
        saved = known["query"]["chart"] if known is not None else None
        # A partial chart needs a saved kind to inherit from; otherwise the chart must name everything it needs.
        options = [FULL_CHARTS]
        if saved is not None:
            options += [st.sampled_from(partial_specs(saved)), st.none()]  # none: this turn changes only the months
        step = data.draw(self.fields(st.just("chart"), chart=st.one_of(*options)))
        self.answer(thread, step, data.draw(st.sampled_from(PINS)))

    @stateful.precondition(lambda self: any(known["query"]["analysis"] == "chart" for known in self.model.values()))
    @stateful.rule(data=st.data())
    def invalid_chart_turn(self, data):
        chart_threads = [thread for thread, known in self.model.items() if known["query"]["analysis"] == "chart"]
        thread = data.draw(st.sampled_from(chart_threads))
        step = patch(analysis="chart", chart=data.draw(st.sampled_from(INVALID_CHARTS)),
                     months=data.draw(st.one_of(st.none(), MONTHS)))
        pin = data.draw(st.sampled_from(PINS))
        before = self.begin(thread, step)
        reply = self.chat.ask(thread, QUESTION, *pin)
        assert reply["thread_id"] == thread and reply["status"] == "clarify"
        assert reply["query"] == before["query"] and reply["changed"] == []
        assert reply["turn"] == before["turn"] + 1 and reply["chart"] == {"kind": "none"}
        # Production keeps the saved query and counts the turn. The new pin is kept as well, but a refused turn
        # reports changed == [], so the pin move is not listed for it.
        self.model[thread] = {"query": before["query"], "turn": before["turn"] + 1, "pin": pin}


TestChartStateMachine = ChartMachine.TestCase
TestChartStateMachine.settings = settings(max_examples=30, stateful_step_count=8, deadline=None)
