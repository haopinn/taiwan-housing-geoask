"""問答｜建議問題按下去一定答得出來，而且不呼叫模型；過期的建議走一般流程，模型挑選失敗時改用程式的順序。

Suggested questions of the pin chat: app.suggest, Conversation.suggestions and POST /api/suggestions.
"""
import json
from unittest.mock import MagicMock

import pytest
from hypothesis import given, settings, strategies as st
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from app import p0b, qwen, suggest
from app.analysis_chat import DEFAULT_QUERY, STARTERS, Conversation, Patch, floor_text, merge, missing_text
from app.llm import ChatFailure
from test_analysis_chat import LAT, LON, ORIGIN, TODAY, Interpreter, client, patch, run_query, talk

NUMBER = st.floats(0.1, 5000, allow_nan=False).map(lambda value: round(value, 1))
FLOOR = st.one_of(st.none(), st.integers(1, 150))
CHART = st.sampled_from([None, None, {"kind": "line", "x": "time", "y": "price_wan_ping"}, {"kind": "hist", "x": "total_wan"}, {"scope": "district"}])
PATCHES = st.builds(
    patch, analysis=st.sampled_from([None, *Patch.model_fields["analysis"].annotation.__args__[0].__args__]),
    kind=st.sampled_from([None, "resale", "presale", "rent", "rent_reported"]), months=st.sampled_from([None, 1, 12, 60, "since_2017"]),
    building_types=st.one_of(st.none(), st.lists(st.sampled_from(suggest.TYPE_ORDER), min_size=1)), radius_m=st.sampled_from([None, 500, 1000]),
    budget_wan=st.one_of(st.none(), NUMBER), area_ping=st.one_of(st.none(), NUMBER), age_years=st.one_of(st.none(), NUMBER),
    rooms=st.one_of(st.none(), st.integers(0, 20)), floor=FLOOR, total_floors=FLOOR, chart=CHART)
RESULTS = st.one_of(st.none(), st.builds(
    lambda n, median: {"scopes": {"nearby": {"n": n, "total_median": median if n >= 5 else None}}}, st.integers(0, 60), NUMBER))


def filled(fields):
    return Patch(**dict.fromkeys(Patch.model_fields) | {"intent": "query"} | fields)


@settings(max_examples=400, deadline=None)
@given(steps=st.lists(PATCHES, max_size=4), status=st.sampled_from(["answered", "clarify", "unsupported"]), result=RESULTS)
def test_every_offer_can_be_answered_from_any_state(steps, status, result):
    query = dict(DEFAULT_QUERY)
    for step in steps:
        query = merge(query, step)[0]
    offers = suggest.candidates(query, status, result)
    assert len(offers) >= suggest.COUNT and len({text for text, _ in offers.values()}) == len(offers)
    for name, (text, fields) in offers.items():
        after = merge(query, filled(fields))[0]
        assert missing_text(after) is None, name
        assert {key: after[key] for key in fields} == fields, name
        assert text == text.strip() and 1 <= len(text) <= 200                       # what AskRequest accepts, unchanged
        assert ("租" in text) == (after["kind"] == "rent") and ("預售" in text) == (after["kind"] == "presale")
        types = after["building_types"]                                            # what the numbers cover is on the button
        assert len(types) == 3 or all(suggest.TYPE_LABELS[one] in text for one in types), name
        assert ("成屋買賣" in text) == (after["kind"] == "resale" != query["kind"])
        if name == "estimate":
            assert floor_text(after) in text                                       # a saved floor is part of the question
        if status == "answered":
            assert (after["kind"], after["analysis"]) != (query["kind"], query["analysis"])
    if status == "clarify" and query["analysis"] == "estimate" and "estimate" in offers and query["kind"] != "rent_reported":
        assert next(iter(offers)) == "estimate"


def test_thin_and_unknown_neighbourhoods_change_what_is_offered():
    query = {**DEFAULT_QUERY, "analysis": "summary"}
    scope = {"n": 20, "total_median": 1530.0}
    offers = suggest.candidates(query, "answered", {"scopes": {"nearby": scope}})
    assert offers["budget"] == ("1,500 萬元以內的成交占多少？", {"kind": "resale", "analysis": "budget", "budget_wan": 1500.0})
    thin = suggest.candidates(query, "answered", {"scopes": {"nearby": {**scope, "n": 19}}})
    assert set(offers) - set(thin) == set(suggest.NEEDS_NEARBY)
    rents = suggest.candidates({**query, "kind": "rent"}, "answered", {"scopes": {"nearby": scope}})
    assert "budget" not in rents and "合理月租" in rents["estimate"][0]              # a rent is not a price to budget with


def test_an_unfinished_estimate_is_completed_with_the_users_own_details():
    query = merge(DEFAULT_QUERY, patch(analysis="estimate", rooms=2, floor=8, total_floors=15, building_types=["apartment"]))[0]
    [(name, (text, fields)), *_] = suggest.candidates(query, "clarify", None).items()
    assert name == "estimate" and text == "30 坪、屋齡 10 年、2 房公寓、8 樓/共 15 樓合理價多少？"
    assert fields["rooms"] == 2 and fields["building_types"] == ["apartment"]


def test_an_analysis_rents_do_not_have_leads_to_what_can_be_asked_about_rents():
    query = {**DEFAULT_QUERY, "analysis": "vs_district", "kind": "rent"}
    assert missing_text(query) and list(suggest.candidates(query, "clarify", None))[:2] == ["estimate", "rent"]


def test_a_button_says_what_the_saved_conditions_change():
    query = {**DEFAULT_QUERY, "analysis": "summary", "kind": "rent", "building_types": ["highrise"]}
    offers = suggest.candidates(query, "answered", None)
    assert next(iter(offers)) == "estimate"                                        # the same market first
    assert offers["vs_district"][0] == "和整個行政區比，這裡貴還是便宜？（成屋買賣，只看住宅大樓）"
    assert offers["by_type"][0] == "公寓、華廈、大樓單價差多少？（成屋買賣）"            # this one looks at all types again


def test_asking_twice_for_the_same_turn_picks_once():
    picks = []
    chat = Conversation(Interpreter(), run_query, lambda: TODAY, pick=lambda *_: picks.append(1) or ["rent", "trend", "by_type"])
    thread = chat.ask(None, list(STARTERS)[0], LON, LAT)["thread_id"]
    assert chat.suggestions(thread, 1) == chat.suggestions(thread, 1) and picks == [1]


def test_only_the_local_model_is_asked_to_pick(monkeypatch):
    """The other instance reads questions with a cloud model, which must not receive the answers."""
    made = []
    for name in ("load_boundary", "SilverSource", "SilverMap", "load_valuation_model", "LiveAnalysis", "ChatTrace", "create_app", "deal_lookup"):
        monkeypatch.setattr(p0b, name, MagicMock())
    monkeypatch.setattr(p0b.uvicorn, "run", lambda *_, **__: None)
    monkeypatch.setattr(p0b, "Conversation", lambda *args, **kwargs: made.append(kwargs.get("pick")))
    assert p0b.main(["--local-qwen"]) == p0b.main([]) == 0
    assert made == [qwen.pick, None]


def test_pressing_an_offer_never_calls_the_model():
    chat, interpreter = talk()
    reply = chat.ask(None, list(STARTERS)[0], LON, LAT)
    assert reply["status"] == "answered" and reply["query"] == {**DEFAULT_QUERY, "analysis": "summary", "months": 12}
    assert {"label": "語言模型", "value": "未使用"} in next(part["items"] for part in reply["evidence"] if part["title"] == "Model Version")
    asked = {list(STARTERS)[0]}
    for _ in range(12):   # goes through the kinds of analysis on the real SQL
        texts = chat.suggestions(reply["thread_id"], reply["turn"])
        assert len(texts) == 3
        text = next((text for text in texts if text not in asked), texts[-1])
        asked.add(text)
        turn = reply["turn"]
        reply = chat.ask(reply["thread_id"], text, LON, LAT)
        assert reply["status"] == "answered" and reply["turn"] == turn + 1 and reply["answer"]
    assert interpreter.calls == [] and len(asked) >= 4


def test_every_kind_of_offer_runs_on_real_sql():
    result = {"scopes": {"nearby": {"n": 60, "total_median": 1500.0}}}
    for kind in ("resale", "rent", "presale"):
        for name, (text, fields) in suggest.candidates({**DEFAULT_QUERY, "kind": kind}, "unsupported", result).items():
            chat, interpreter = talk()
            chat.threads["t"] = (0, {text: fields})
            reply = chat.ask("t", text, LON, LAT)
            assert reply["status"] == "answered" and reply["query"]["analysis"] == fields["analysis"], (kind, name)
            assert interpreter.calls == []


def test_other_wording_and_stale_offers_go_through_the_model():
    chat, interpreter = talk(patch(months=36), patch(analysis="by_type"), patch(analysis="trend"))
    first = chat.ask(None, list(STARTERS)[0], LON, LAT)
    thread = first["thread_id"]
    [offer, *_] = chat.suggestions(thread, 1)
    chat.ask(thread, "改成近三年", LON, LAT)
    assert chat.suggestions(thread, 1) == []                                    # turn 1 is no longer the latest
    chat.ask(thread, offer, LON, LAT)                                           # offered after turn 1, asked after turn 2
    chat.ask(thread, list(STARTERS)[0], LON, LAT)                               # a starter is for the first turn only
    assert [question for question, _ in interpreter.calls] == ["改成近三年", offer, list(STARTERS)[0]]


def test_a_failed_turn_keeps_the_offers():
    chat, interpreter = talk(ChatFailure(504, "模型回應逾時。"))
    thread = chat.ask(None, list(STARTERS)[0], LON, LAT)["thread_id"]
    [offer, *_] = chat.suggestions(thread, 1)
    with pytest.raises(ChatFailure):
        chat.ask(thread, "別的問題", LON, LAT)
    assert chat.ask(thread, offer, LON, LAT)["turn"] == 2 and len(interpreter.calls) == 1


def failing(*_):
    raise ChatFailure(504, "本機 Qwen回應逾時。")


@pytest.mark.parametrize(("pick", "expected"), [
    (lambda *_: ["rent", "age_price", "trend"], ["rent", "age_price", "trend"]),
    (lambda *_: ["rent", "rent", "rent"], ["rent", "vs_district", "trend"]),
    (lambda *_: ["nonsense", "rent"], ["rent", "vs_district", "trend"]),
    (failing, ["vs_district", "trend", "estimate"]), (None, ["vs_district", "trend", "estimate"])])
def test_a_failed_or_repeated_pick_falls_back_to_the_programs_order(pick, expected):
    chat = Conversation(Interpreter(patch(intent="unsupported", reason="out_of_scope")), run_query, lambda: TODAY, pick=pick)
    thread = chat.ask(None, "今天天氣如何？", LON, LAT)["thread_id"]
    offers = suggest.candidates(DEFAULT_QUERY, "unsupported", None)
    assert chat.suggestions(thread, 1) == [offers[name][0] for name in expected]


def test_an_unfinished_question_is_offered_first_whatever_the_model_would_pick():
    chat = Conversation(Interpreter(patch(analysis="estimate", rooms=2)), run_query, lambda: TODAY, pick=lambda *_: ["rent", "trend", "by_type"])
    thread = chat.ask(None, "兩房合理價", LON, LAT)["thread_id"]
    assert chat.suggestions(thread, 1)[0].endswith("2 房住宅大樓合理價多少？")


def test_the_picker_can_only_answer_with_the_given_names(monkeypatch):
    replies = iter([{"ids": ["b", "a", "c"]}, {"ids": ["b", "a", "x"]}, {"ids": ["b", "a", "x"]}])
    asked = []

    def answer(messages, info):
        asked.append((messages[-1], info.model_settings))
        return ModelResponse(parts=[TextPart(json.dumps(next(replies)))])

    monkeypatch.setattr(qwen, "qwen_model", lambda: FunctionModel(answer))
    options = {"a": "甲", "b": "乙", "c": "丙", "d": "丁"}
    assert qwen.pick("問", "答", options) == ["b", "a", "c"]
    assert asked[0][1]["timeout"] == qwen.PICK_TIMEOUT
    with pytest.raises(ChatFailure):
        qwen.pick("問", "答", options)


def test_the_endpoint_offers_nothing_outside_or_for_unknown_threads():
    chat, _ = talk(patch(analysis="summary"))
    with client(chat) as browser:
        def offered(**body):
            return browser.post("/api/suggestions", headers=ORIGIN, json=body)
        reply = browser.post("/api/ask", headers=ORIGIN, json={"question": list(STARTERS)[1], "longitude": LON, "latitude": LAT}).json()
        thread = reply["thread_id"]
        assert len(offered(thread_id=thread, turn=1).json()["suggestions"]) == 3
        assert offered(thread_id=thread, turn=2).json() == {"suggestions": []}
        assert offered(thread_id="unknown", turn=1).json() == {"suggestions": []}
        assert "unknown" not in chat.graph.checkpointer.storage                    # asking must not grow the memory
        browser.post("/api/ask", headers=ORIGIN, json={"thread_id": thread, "question": "海上", "longitude": 119.0, "latitude": LAT})
        assert offered(thread_id=thread, turn=2).json() == {"suggestions": []}
        for bad in ({"thread_id": thread}, {"thread_id": thread, "turn": 0}, {"thread_id": "", "turn": 1}, {"thread_id": thread, "turn": 1, "x": 1}):
            assert offered(**bad).status_code == 422
        assert browser.post("/api/suggestions", json={"thread_id": thread, "turn": 1}).status_code == 403
    with client(None) as browser:
        assert browser.post("/api/suggestions", headers=ORIGIN, json={"thread_id": "t", "turn": 1}).status_code == 503
