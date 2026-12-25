"""問答｜本機 Qwen 判讀出的期間、半徑、市場與樓層，一律以問題原文為準；問每坪不會答成整戶總價；有衝突只重試一次，不會覆寫已存的條件；問總價不會答成每坪；過去漲跌、租金行情與「比行政區貴嗎」不誤拒，點名其他地方仍拒答。

Offline regressions for the opt-in P0b Qwen path.
"""
import csv
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from hypothesis import assume, given, settings, strategies as st
from pydantic_ai.messages import ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel

from app import qwen
from app.analysis_chat import DEFAULT_QUERY, Conversation, merge
from app.llm import ChatFailure
from test_analysis_chat import LAT, LON, ORIGIN, TODAY, client, patch, run_query, section


def scripted(monkeypatch, **fields):
    classify = Mock(return_value=patch(**fields))
    monkeypatch.setattr(qwen, "qwen_classify", classify)
    return classify


def test_move_pin_cannot_change_conditions(monkeypatch):
    query = {**DEFAULT_QUERY, "analysis": "summary", "months": 12, "building_types": ["highrise"]}
    scripted(monkeypatch, analysis="trend", months=60, kind="rent", radius_m=500, building_types=["apartment"],
             area_ping=20, age_years=10, rooms=2, budget_wan=900, floor=8, total_floors=15)
    proposed = qwen.interpret_local("那這裡呢？", query)
    assert merge(query, proposed) == (query, [])


def test_period_is_independent_of_age_and_chart_grain(monkeypatch):
    scripted(monkeypatch, analysis="chart", chart={"kind": "line", "x": "time", "grain": "year"}, months=60)
    annual = qwen.interpret_local("畫一年半以來每年的單價走勢", None)
    assert annual.months == 18 and annual.chart.grain == "year"
    rolling = qwen.interpret_local("近三年房價趨勢圖", None)
    assert rolling.months == 36 and rolling.chart.grain is None
    assert qwen.period("這個行政區的年度單價走勢", 60) is None
    assert qwen.period("屋齡改成五年", 60) is None
    assert qwen.period("改成 2017 萬", 60) is None
    with pytest.raises(ChatFailure):
        qwen.period("近100個月", 60)


@pytest.mark.parametrize(("text", "expected"), [
    ("8樓", (8, None)), ("8樓/15樓", (8, 15)), ("8F/15F", (8, 15)), ("8f/15f", (8, 15)), ("8/15樓", (8, 15)), ("8樓／共15樓", (8, 15)),
    ("8樓，共15層", (8, 15)), ("八樓總樓層十五", (8, 15)), ("總共15層的8樓", (8, 15)), ("15層大樓的8樓", (8, 15)), ("第8層", (8, None)),
    ("12樓之3", (12, None)), ("公寓五樓", (5, None)), ("五層公寓", (None, 5)), ("樓高二十一層", (None, 21)), ("15層樓", (None, 15)),
    ("共15樓", (None, 15)), ("總樓層改成20", (None, 20)), ("改成十二樓", (12, None)), ("3房2廳30坪屋齡10年8樓", (8, None)),
    ("住宅大樓", (None, None)), ("這棟大樓30坪", (None, None)), ("總共30坪3房", (None, None)), ("地下一樓", (None, None)), ("B1樓", (None, None)),
    ("8樓/3房/30坪", (8, None)), ("8樓/30坪/3房", (8, None)), ("30坪/8樓/15樓", (8, 15)), ("8樓/15，30坪", (8, 15)), ("8樓/15", (8, 15)),
    ("15層住宅大樓的8樓", (8, 15)), ("12層電梯大樓3樓", (3, 12)), ("地上15層地下3層的8樓", (8, 15)), ("一共15層8樓", (8, 15)),
    ("一共十五層八樓", (8, 15)), ("一層兩戶的華廈", (None, None)), ("一層4戶，8樓", (8, None)), ("一百零一樓", (None, None)),
    ("地下十一樓", (None, None)), ("B12樓", (None, None)), ("一百二十樓", (None, None)),
    ("樓層高一點比較貴嗎", (None, None)), ("近5年的房價", (None, None)), ("2/3的人", (None, None))])
def test_floors_are_read_from_the_question(text, expected):
    assert qwen.floors(text) == expected


def spelled(number):
    ones = "零一二三四五六七八九"
    if number < 10:
        return ones[number]
    return ("" if number < 20 else ones[number // 10]) + "十" + (ones[number % 10] if number % 10 else "")


@settings(max_examples=300, deadline=None)
@given(floor=st.integers(1, 99), total=st.integers(1, 99), chinese=st.booleans(),
       phrase=st.sampled_from(["{f}樓共{t}樓", "{f}樓/{t}樓", "{f}F/{t}F", "{f}/{t}樓", "{f}樓，總樓層{t}", "總共{t}層的{f}樓", "{t}層大樓的{f}樓",
                              "一共{t}層{f}樓", "{t}層住宅大樓的{f}樓", "地上{t}層地下3層，{f}樓"]),
       sentence=st.sampled_from(["{}", "華廈/{}/30坪/3房/屋齡10年", "一層兩戶的大樓，{}，30坪", "這間30坪、屋齡10年、3房的華廈，{}，合理價多少？", "那{}呢", "二十坪兩房屋齡五年{}月租多少"]))
def test_any_floor_and_total_are_read_in_any_usual_wording(floor, total, chinese, phrase, sentence):
    say = spelled if chinese else str
    assert qwen.floors(sentence.format(phrase.format(f=say(floor), t=say(total)))) == (floor, total)


def test_a_space_keeps_two_numbers_apart(monkeypatch):
    scripted(monkeypatch, analysis="estimate", area_ping=30, rooms=3, age_years=20)
    for text, expected in (("30坪 3房 屋齡 20 8樓", (8, None)), ("屋齡 5 8 樓 / 15 樓", (8, 15)), ("屋齡 5 12/25樓", (12, 25))):
        read = qwen.interpret_local(text, None)
        assert (read.floor, read.total_floors) == expected, text


def test_the_question_decides_the_floor_not_the_model(monkeypatch):
    query = {**DEFAULT_QUERY, "analysis": "estimate", "floor": 8, "total_floors": 15}
    scripted(monkeypatch, floor=15, total_floors=8)                    # the model swapped them
    assert merge(query, qwen.interpret_local("8F/15F", None))[0]["floor"] == 8
    updated, changed = merge(query, qwen.interpret_local("換三房", query))
    assert (updated["floor"], updated["total_floors"]) == (8, 15) and "floor" not in changed
    scripted(monkeypatch, analysis="chart", floor=8, chart={"kind": "hist", "x": "total_wan"})
    assert qwen.interpret_local("畫8樓的總價直方圖", None).floor is None      # charts have no floor filter
    with pytest.raises(ChatFailure) as error:
        qwen.interpret_local("改成200樓", query)
    assert error.value.status == 422


REFUSED = dict(intent="unsupported", reason="rent_trend")


@pytest.mark.parametrize(("text", "months"), [
    ("最近三年漲了多少？", 36), ("房價這五年變化大嗎？", 60), ("這附近過去五年的房價走勢？", 60), ("這裡近兩年有沒有漲", 24),
    ("過去一年跌了多少", 12), ("近三年之內漲了多少", 36), ("三年以來漲了多少", 36), ("這一帶近三年漲幅如何", 36), ("附近近四年單價趨勢", 48), ("最近 6 個月漲還是跌？", 6)])
@pytest.mark.parametrize("reason", ["rent_trend", "forecast"])
def test_a_question_about_past_changes_is_not_refused(monkeypatch, text, months, reason):
    scripted(monkeypatch, **{**REFUSED, "reason": reason})
    read = qwen.interpret_local(text, {**DEFAULT_QUERY, "analysis": "summary", "months": 12})
    assert (read.intent, read.reason, read.analysis, read.months) == ("query", None, "trend", months)


@pytest.mark.parametrize("text", [
    "這三年會漲多少？", "未來三年漲多少", "明年會漲嗎", "近三年租金漲多少", "近三年房價和租金走勢差多少", "南港近三年漲了多少",
    "台積電近三年漲了多少", "近三年房貸利率變化", "漲了多少", "預測近三年走勢",
    "三年之內漲多少？", "一年之內跌多少？", "這附近三年之內漲多少？", "三年內漲跌如何", "這附近五年漲幅",     # no past period is named
    "大有近三年漲了多少？", "大和過去五年走勢", "貴和近三年漲了多少", "百年近三年漲了多少"])                   # villages made of common words
def test_future_rent_other_places_and_other_goods_stay_refused(monkeypatch, text):
    scripted(monkeypatch, **REFUSED)
    assert qwen.interpret_local(text, None).intent == "unsupported"


@pytest.mark.parametrize("reason", ["other_place", "out_of_scope"])
def test_only_a_reason_the_question_contradicts_is_overruled(monkeypatch, reason):
    scripted(monkeypatch, **{**REFUSED, "reason": reason})
    assert qwen.interpret_local("最近三年漲了多少？", None).reason == reason


@pytest.mark.parametrize(("text", "expected"), [
    ("跟整個區比起來呢？", True), ("這裡比全區貴嗎？", True), ("整個區的房價如何", True), ("和整個行政區比，這裡貴還是便宜？", True),
    ("這附近和全區的單價差多少", True), ("全區近三年的走勢", True), ("這個行政區的行情", True), ("本區的總價分布", True),
    ("南港那邊整個區的行情如何", False), ("信義區整個區的房價", False), ("板橋全區近三年走勢", False), ("東湖整個行政區貴嗎", False),
    ("台北車站那邊全區行情", False), ("整個區的治安如何", False), ("全區停電了嗎", False), ("整個區域的學區", False)])
def test_the_whole_district_means_the_pins_own_only_without_another_name(text, expected):
    assert qwen.names_district(text) is expected


STATIONS = sorted({row["name"] for row in csv.DictReader(
    (Path(__file__).parents[1] / "dbt/seeds/reference/rail_stations.csv").read_text(encoding="utf-8").splitlines())})


@settings(max_examples=500, deadline=None)
@given(name=st.sampled_from(STATIONS), suffix=st.sampled_from(["", "站", "那邊", "附近"]), data=st.data(),
       sentence=st.sampled_from(["最近三年漲了多少", "跟整個區比起來呢", "這附近過去五年的房價走勢", "這裡比全區貴嗎"]))
def test_a_station_name_anywhere_in_the_question_is_another_place(name, suffix, data, sentence):
    assert qwen.about_here(sentence)
    at = data.draw(st.integers(0, len(sentence)))
    assert not qwen.about_here(sentence[:at] + name + suffix + sentence[at:])


def test_radius_must_match_explicit_distance(monkeypatch):
    scripted(monkeypatch, analysis="summary", radius_m=1000)
    assert qwen.interpret_local("半公里內的行情", None).radius_m == 500
    assert qwen.interpret_local("0.5 km", None).radius_m == 500
    assert qwen.radius("一千公尺") == 1000
    with pytest.raises(ChatFailure):
        qwen.interpret_local("改成八百公尺", None)


def test_unrestricted_building_types_come_from_the_question(monkeypatch):
    query = {**DEFAULT_QUERY, "analysis": "total_hist", "building_types": ["highrise"], "radius_m": 500}
    scripted(monkeypatch, radius_m=1000)  # the model dropped "屋型不限"
    updated, changed = merge(query, qwen.interpret_local("改回 1 公里，屋型不限", query))
    assert updated == {**query, "radius_m": 1000, "building_types": DEFAULT_QUERY["building_types"]}


def test_district_and_building_comparisons_use_different_tools(monkeypatch):
    scripted(monkeypatch, analysis="by_type")
    assert qwen.interpret_local("圖釘和本區的價差", None).analysis == "vs_district"
    assert qwen.interpret_local("本區附近公寓和大樓的價差", None).analysis == "by_type"


WHOLE_HOME = [{**DEFAULT_QUERY, "analysis": "total_hist"}, {**DEFAULT_QUERY, "analysis": "budget", "budget_wan": 2000.0}]


@given(ask=st.sampled_from(["每坪多少？", "一坪多少錢", "單價多少", "買一坪要花多少錢？", "每坪 60 萬以內的成交占幾成？", "單價六十萬以上的多嗎", "一坪大概多少錢？"]),
       about=st.sampled_from(["", "近一年", "大樓", "這附近近兩年公寓", "30 坪的", "這個行政區", "那"]),
       guess=st.sampled_from([None, "total_hist", "budget"]), amount=st.sampled_from([None, 60.0]),
       query=st.sampled_from([None, *WHOLE_HOME]))
def test_a_price_per_ping_is_never_answered_with_the_price_of_a_home(ask, about, guess, amount, query):
    with pytest.MonkeyPatch.context() as monkeypatch:
        scripted(monkeypatch, analysis=guess, budget_wan=amount)
        read = qwen.interpret_local(about + ask, query)
    assert (read.analysis, read.budget_wan) == ("summary", None)


@pytest.mark.parametrize(("text", "guess", "amount"), [
    ("每坪和總價各多少？", "total_hist", None), ("每坪多少？2000 萬能買到幾成？", "budget", 2000.0), ("2000 萬能買到幾成，每坪多少？", "budget", 2000.0),
    ("公寓和大樓每坪差多少？", "by_type", None), ("屋齡和單價有關係嗎", "age_price", None), ("近三年單價走勢", "trend", None),
    ("30 坪、屋齡 10 年、三房大樓每坪合理多少？", "estimate", None), ("一般人的預算能買到幾成？", "budget", None)])
def test_other_questions_keep_the_analysis_the_model_chose(monkeypatch, text, guess, amount):
    scripted(monkeypatch, analysis=guess, budget_wan=amount)
    read = qwen.interpret_local(text, None)
    assert (read.analysis, read.budget_wan) == (guess, amount)


@pytest.mark.parametrize(("question", "expected"), [
    ("大樓的租金行情如何？", {"analysis": "summary", "kind": "rent", "building_types": ["highrise"], "months": None}),
    ("租金行情多少？", {"analysis": "summary", "kind": "rent", "building_types": None}),
    ("近一年租金每坪多少？", {"analysis": "summary", "kind": "rent", "months": 12}),
    ("這裡比行政區貴多少？", {"analysis": "vs_district", "kind": None}),
    ("近兩年比行政區貴嗎？", {"analysis": "vs_district", "months": 24}),
    ("一坪多少？", {"analysis": "summary", "kind": None}),
])
@pytest.mark.parametrize("reason", ["rent_trend", "other_place", "out_of_scope"])
def test_a_refused_question_about_rents_or_the_district_is_answered(monkeypatch, question, expected, reason):
    scripted(monkeypatch, intent="unsupported", reason=reason)
    patch = qwen.interpret_local(question, None)
    assert (patch.intent, patch.reason) == ("query", None)
    assert {field: getattr(patch, field) for field in expected} == expected


@pytest.mark.parametrize("question", [
    "南港的租金行情如何？", "台中車站周圍的租金行情多少？", "信義區比行政區貴多少？", "南港那邊整個區的行情如何？",
    "租金和房價哪個漲得快？", "這裡的租金和房價差多少？", "租金走勢如何？", "租金行情多少？順便寫一首詩", "租客的電話多少？", "台積電一股多少？",
    "明年租金行情多少？", "這附近的學區好不好？",
])
def test_a_refusal_stands_when_the_question_names_anything_else(monkeypatch, question):
    scripted(monkeypatch, intent="unsupported", reason="other_place")
    assert qwen.interpret_local(question, None).intent == "unsupported"


@settings(deadline=None)
@given(asked=st.sampled_from(["租金行情多少？", "大樓的租金行情如何？", "這裡比行政區貴多少？", "一坪多少？", "近一年租金每坪多少？"]),
       extra=st.text(st.characters(min_codepoint=0x4E00, max_codepoint=0x9FFF), min_size=2, max_size=6), front=st.booleans())
def test_words_the_parser_does_not_know_keep_the_refusal(asked, extra, front):
    assume(not qwen.about_here(qwen.SUBJECT.sub("，", extra)))
    text = extra + asked if front else asked + extra
    assume(not qwen.about_here(qwen.SUBJECT.sub("，", text)))  # the joint itself may spell a known word
    with pytest.MonkeyPatch.context() as monkeypatch:
        scripted(monkeypatch, intent="unsupported", reason="other_place")
        assert qwen.interpret_local(text, None).intent == "unsupported"


@pytest.mark.parametrize(("question", "guess", "budget", "query", "expected"), [
    ("一整戶的總價通常多少？", "budget", None, None, "total_hist"),
    ("買一間總價大概多少錢？", "summary", None, None, "total_hist"),
    ("那總價呢？", None, None, {**DEFAULT_QUERY, "analysis": "summary"}, "total_hist"),
    ("總價 2000 萬以內占多少？", "budget", 2000.0, None, "budget"),
    ("同樣總價買公寓呢？", None, None, {**DEFAULT_QUERY, "analysis": "budget", "budget_wan": 2000.0}, None),
    ("每坪和總價各多少？", "summary", None, None, "summary"),
])
def test_a_total_price_is_not_answered_per_ping_or_with_a_question(monkeypatch, question, guess, budget, query, expected):
    scripted(monkeypatch, analysis=guess, budget_wan=budget)
    assert qwen.interpret_local(question, query).analysis == expected


@given(size=st.integers(2, 99), chinese=st.booleans())
def test_the_size_of_a_home_is_not_a_price_per_ping(size, chinese):
    with pytest.MonkeyPatch.context() as monkeypatch:
        scripted(monkeypatch, analysis="total_hist")
        assert qwen.interpret_local(f"{spelled(size) if chinese else size}坪的房子一戶多少錢？", None).analysis == "total_hist"


def test_chart_edits_keep_unmentioned_query_and_axes(monkeypatch):
    spec = {"kind": "line", "x": "time", "y": "price_wan_ping", "scope": "district", "grain": "year"}
    query = {**DEFAULT_QUERY, "analysis": "chart", "chart": spec, "months": 12}
    classify = scripted(monkeypatch, analysis="chart", months=36, radius_m=500,
                        chart={"kind": "bars", "x": "building_type", "y": "rooms", "scope": "nearby"})
    updated, changed = merge(query, qwen.interpret_local("改成長條圖", query))
    assert classify.call_args.args[2] is qwen.ChartTurn
    assert changed == ["chart"] and updated["chart"] == {**spec, "kind": "bars"}
    updated, _ = merge(updated, qwen.interpret_local("x 軸改成屋型", updated))
    assert updated["chart"] == {"kind": "bars", "x": "building_type", "y": "price_wan_ping", "scope": "district"}


@pytest.mark.parametrize(("question", "market"), [
    ("估算這間預售華廈的合理價", "presale"), ("改回成屋", "resale"), ("同一間要出租呢？", "rent"),
    ("畫歷年已申報住宅租約走勢", "rent_reported"),
])
def test_market_comes_from_the_question(monkeypatch, question, market):
    scripted(monkeypatch, kind="rent" if market == "resale" else "resale")
    assert qwen.interpret_local(question, None).kind == market


def test_regional_yield_paired_with_resale(monkeypatch):
    scripted(monkeypatch, kind="rent", analysis="chart",
             chart={"kind": "scatter", "x": "price_cagr", "y": "gross_rental_yield"})
    assert qwen.interpret_local("畫附近年化漲幅與毛租金報酬率散點圖", None).kind == "resale"


def test_refusal_cannot_become_a_market_change(monkeypatch):
    scripted(monkeypatch, intent="unsupported", reason="other_place", kind="rent", analysis="estimate")
    answer = qwen.interpret_local("別的城市租金如何？", DEFAULT_QUERY)
    assert answer.intent == "unsupported" and answer.reason == "other_place" and answer.kind is None


def test_conflict_never_overwrites_a_saved_query(monkeypatch):
    classify = scripted(monkeypatch, analysis="summary", months=12)
    chat = Conversation(qwen.interpret_local, run_query, lambda: TODAY, model=qwen.MODEL)
    first = chat.ask(None, "最近一年房價", LON, LAT)
    with pytest.raises(ChatFailure) as error:
        chat.ask(first["thread_id"], "改成預售和成屋", LON, LAT)
    assert error.value.status == 422
    classify.return_value = patch(months=36, kind="rent", analysis="estimate")
    after = chat.ask(first["thread_id"], "近三年", LON, LAT)
    assert after["query"] == {**first["query"], "months": 36} and after["turn"] == 2


def test_local_ask_uses_correct_model_and_disclosure(monkeypatch):
    classify = scripted(monkeypatch, analysis="vs_district")
    chat = Conversation(qwen.interpret_local, run_query, lambda: TODAY, model=qwen.MODEL)
    with client(chat) as browser:
        page = browser.get("/").text
        assert "本機 Qwen" in page and "OpenAI" not in page
        data = browser.post("/api/ask", headers=ORIGIN, json={
            "question": "這附近比所在行政區貴多少？", "longitude": LON, "latitude": LAT,
        }).json()
    assert classify.call_args.args[2] is qwen.QueryTurn
    assert data["status"] == "answered" and data["query"]["analysis"] == "vs_district"
    assert section(data, "Model Version")["items"][0]["value"] == qwen.MODEL


def local_replies(monkeypatch, *replies):
    """The local model answers each request with the next reply; returns the user text each request carried."""
    seen = []

    def answer(messages, info):
        seen.append([part.content for message in messages for part in message.parts
                     if isinstance(part, UserPromptPart)])
        fields = replies[min(len(seen), len(replies)) - 1]
        body = {**dict.fromkeys(qwen.QueryTurn.model_fields), "intent": "query", **fields}
        return ModelResponse(parts=[TextPart(json.dumps(body))])

    monkeypatch.setattr(qwen, "qwen_model", lambda: FunctionModel(answer))
    return seen


def test_conflict_retries_once_then_guards_still_apply(monkeypatch):
    query = {**DEFAULT_QUERY, "analysis": "summary", "months": 12}
    seen = local_replies(monkeypatch, {"radius_m": 500}, {"radius_m": 500})  # a pin move must not shrink the radius
    updated, changed = merge(query, qwen.interpret_local("那這裡呢？", query))
    assert len(seen) == 2 and any("radius_m 應為 null" in text for text in seen[1])
    assert updated == query and changed == []


def test_agreeing_replies_and_unanswerable_questions_are_not_retried(monkeypatch):
    seen = local_replies(monkeypatch, {"analysis": "summary", "months": 12})
    assert qwen.interpret_local("最近一年房價", None).months == 12 and len(seen) == 1
    seen = local_replies(monkeypatch, {"analysis": "summary", "radius_m": 1000})
    with pytest.raises(ChatFailure) as error:
        qwen.interpret_local("改成八百公尺", None)
    assert error.value.status == 422 and len(seen) == 1


def test_invalid_local_replies_name_the_local_model(monkeypatch):
    monkeypatch.setattr(qwen, "qwen_model", lambda: FunctionModel(
        lambda messages, info: ModelResponse(parts=[TextPart('{"intent": "query"}')])))
    with pytest.raises(ChatFailure) as error:
        qwen.interpret_local("附近房價", None)
    assert error.value.status == 502 and str(error.value).startswith("本機 Qwen")
