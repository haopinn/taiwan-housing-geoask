"""問答｜多步驟問答的比較：計分程式看得出單位、範圍、屋型與期間說錯，查詢次數有上限，中斷後可以接著跑。

evals/agent_designs compares designs offline; nothing in the app imports it.
"""
import json

import pytest
from hypothesis import given, strategies as st
from pydantic_ai.exceptions import ModelQuotaExceededError, ModelRateLimitError, ModelUnavailableError
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from app.analysis_chat import DEFAULT_QUERY, missing_text
from evals.agent_designs import run, score
from test_analysis_chat import LAT, LON, TODAY, run_query

APARTMENT = "近 12 個月，圖釘 1 公里內有座標的成交 183 筆，單價中位數 91.5 萬元/坪；臺北市中山區成交 549 筆，單價中位數 85.1 萬元/坪。"
SHARE = "2,000 萬元以內的成交占比：圖釘 1 公里內有座標的成交 {}%，臺北市中山區 28%（10,898 筆）。"
ESTIMATE = ("實驗性估計：住宅大樓 30 坪、屋齡 10 年、3 房，約 137.6 萬元/坪（95% 區間 102.6–184.6），總價約 4,128 萬元"
            "（3,078–5,538 萬元），不含車位。")


def step(answer, **query):
    return {"question": "查詢", "status": "answered", "answer": answer, "revision": "r", "query": {**DEFAULT_QUERY, **query},
            "scopes": {"nearby": {"n": 183, "median": 91.5, "total_median": 1530.0}, "district": {"n": 549, "median": 85.1}}}


SUMMARY = step(APARTMENT, analysis="summary", months=12)
SHARES = [step(SHARE.format(23), analysis="budget", budget_wan=2000.0, building_types=["apartment"]),
          step(SHARE.format(7), analysis="budget", budget_wan=2000.0, building_types=["highrise"])]


@pytest.mark.parametrize("answer", [
    "這附近近一年單價中位數 91.5 萬元/坪，中山區 85.1 萬元/坪。", "附近每坪約 92 萬元，成交 183 筆；行政區每坪 85.1 萬。",
    "近 12 個月附近成交 183 筆，單價中位數為 91.5 萬/坪。", "臺北市中山區成交 549 筆，整個行政區每坪 85.1 萬。"])
def test_a_faithful_answer_has_no_problem(answer):
    assert score.problems(answer, "這附近近一年單價多少？", [SUMMARY]) == []


@pytest.mark.parametrize(("answer", "kind", "why"), [
    ("這附近一戶的總價約 91.5 萬元。", "meaning", "unit"),                       # a price per ping told as the price of a home
    ("這附近總價中位數 91.5 萬。", "meaning", "unit"),
    ("中山區單價中位數 91.5 萬元/坪。", "meaning", "scope"),
    ("近三年附近單價中位數 91.5 萬元/坪。", "meaning", "months"),
    ("西屯區近一年成交 549 筆。", "meaning", "place"),                            # another district's name on this district's count
    ("附近比行政區貴 7.5%。", "made_up", None), ("附近單價中位數 95.1 萬元/坪。", "made_up", None)])
def test_a_wrong_meaning_or_a_new_number_is_found(answer, kind, why):
    [problem] = score.problems(answer, "這附近近一年單價多少？", [SUMMARY])
    assert (problem["kind"], problem.get("why")) == (kind, why)


def test_a_number_in_brackets_belongs_to_the_type_before_it():
    done = step("圖釘 1 公里內有座標的成交：公寓 78.6 萬元/坪、華廈 90.8 萬元/坪、住宅大樓 92.9 萬元/坪。", analysis="by_type")
    assert score.problems("大樓最高（92.9 萬元/坪），比公寓（78.6 萬元/坪）和華廈（90.8 萬元/坪）都高。", "", [done]) == []
    assert score.problems("大樓最高（92.9 萬元/坪），比公寓（90.8 萬元/坪）和華廈（78.6 萬元/坪）都高。", "", [done])


def test_a_gap_answers_how_much_dearer():
    done = step("附近單價中位數 90.3 萬元/坪，比臺北市中山區高 18.7%（行政區 76.1 萬元/坪）。", analysis="vs_district")
    assert score.states("附近比中山區高 18.7%。", score.required("versus", done)[0])
    assert not score.states("附近比中山區高 18.7%。", score.required("price", done)[0])


def test_swapped_building_types_are_found():
    assert score.problems("2,000 萬元以內，公寓占 23%，大樓占 7%。", "2000 萬", SHARES) == []
    assert {p["why"] for p in score.problems("2,000 萬元以內，公寓占 7%，大樓占 23%。", "2000 萬", SHARES)} == {"types"}


def test_the_ranges_of_an_estimate_keep_their_units():
    done = step(ESTIMATE, analysis="estimate", building_types=["highrise"])
    assert score.problems("大樓合理價約 137.6 萬元/坪（95% 區間 102.6–184.6 萬元/坪），總價約 4,128 萬元（3,078–5,538 萬元）。", "30 坪", [done]) == []
    assert [p["why"] for p in score.problems("總價區間 102.6–184.6 萬元。", "30 坪", [done])] == ["unit", "unit"]


def test_the_start_of_a_trend_is_a_known_price():
    done = step("圖釘 1 公里內有座標的成交的季度單價中位數從 2023-Q4 的 35.1 到 2026-Q3 的 27.9 萬元/坪。", analysis="trend", months=36)
    assert score.problems("附近單價中位數從 35.1 萬元/坪到 27.9 萬元/坪。", "", [done]) == []


def test_the_dearest_type_is_enough_when_only_that_is_asked():
    done = step("圖釘 1 公里內有座標的成交：公寓 78.6 萬元/坪、住宅大樓 92.9 萬元/坪。最高比最低多 18.2%。", analysis="by_type")
    assert score.required("top", done) == [[(92.9, "per_ping")]] and len(score.required("types", done)) == 2


@given(value=st.floats(1, 5000).map(lambda value: round(value, 1)), other=st.floats(1, 5000).map(lambda value: round(value, 1)))
def test_every_changed_price_is_found_and_every_copied_one_is_not(value, other):
    result = [step(f"圖釘 1 公里內有座標的成交 9 筆，單價中位數 {value:,} 萬元/坪。", analysis="summary")]
    assert score.problems(f"附近單價中位數 {value:,} 萬元/坪。", "", result) == []
    found = score.problems(f"附近單價中位數 {other:,} 萬元/坪。", "", result)
    assert bool(found) == (not score.equal(other, value))


def row(design, answer, *steps, error=None):
    return {"design": design, "answer": answer, "steps": list(steps), "error": error}


BOTH = {"question": "2000 萬買公寓和大樓各幾成？", "parts": [
    {"ask": "share", "any": [[{"analysis": ["budget"], "budget_wan": 2000, "building_types": [name]}]]} for name in ("apartment", "highrise")]}


def test_every_part_must_be_asked_and_stated():
    assert score.judge(BOTH, row("split", "", *SHARES))["ok"]
    assert score.judge(BOTH, row("split", "", SHARES[0]))["parts"] == [True, False]
    assert score.judge(BOTH, row("tools", "公寓 23%，大樓 7%。", *SHARES))["ok"]
    assert score.judge(BOTH, row("tools", "公寓 23%。", *SHARES))["parts"] == [True, False]
    assert not score.judge(BOTH, row("split", "", *SHARES, error="超過查詢次數上限"))["ok"]


def test_a_condition_nobody_asked_for_is_wrong():
    narrowed = {**SHARES[0], "query": {**SHARES[0]["query"], "months": 12}}
    assert score.judge(BOTH, row("split", "", narrowed, SHARES[1]))["parts"] == [False, True]


def test_a_budget_taken_from_an_earlier_result_must_be_that_result():
    question = {"question": "公寓總價中位數當預算，大樓能買到幾成？", "parts": [
        {"ask": "total", "any": [[{"analysis": ["total_hist"], "building_types": ["apartment"]}]]},
        {"ask": "share", "any": [[{"analysis": ["budget"], "budget_wan": {"median_of": 0}, "building_types": ["highrise"]}]]}]}
    total = step("總價中位數 1,530 萬元", analysis="total_hist", building_types=["apartment"])
    for budget, expected in ((1530.0, True), (1500.0, False), (2000.0, False)):
        share = step(SHARE.format(7), analysis="budget", budget_wan=budget, building_types=["highrise"])
        assert score.judge(question, row("split", "", total, share))["parts"] == [True, expected], budget


def test_answering_what_had_to_be_refused_fails():
    question = {"question": "近一年單價多少？南港呢？", "decline": "南港", "parts": [{"ask": "price", "any": [[{"analysis": ["summary"], "months": 12}]]}]}
    assert score.judge(question, row("split", "", SUMMARY))["ok"]
    assert not score.judge(question, row("split", "", SUMMARY, step(APARTMENT, analysis="summary")))["ok"]


def scripted(*replies):
    replies = iter(replies)
    return run.Counted(FunctionModel(lambda messages, info: ModelResponse(parts=next(replies))))


def call(**fields):
    return ToolCallPart("query", {"step": fields} if "step" in run.Step.model_fields else fields)


def pin():
    return run.Pin(run_query, lambda: TODAY, LON, LAT)


def test_the_agent_may_query_several_times_and_is_told_what_is_missing():
    model = scripted([call(analysis="budget")], [call(analysis="budget", budget_wan=2000)], [call(analysis="summary", months=12)], [TextPart("好")])
    done = run.answer("tools", model, "問", pin())
    assert done["error"] is None and done["answer"] == "好" and done["requests"] == 4
    assert [step["query"]["analysis"] for step in done["steps"]] == ["budget", "summary"]   # the incomplete call never ran


def test_the_agent_cannot_query_without_end():
    done = run.answer("tools", scripted(*[[call(analysis="summary", months=month)] for month in range(1, 20)]), "問", pin())
    assert done["error"] and len(done["steps"]) == run.MAX_CALLS


def test_the_agents_tool_reaches_only_complete_queries():
    schema = run.Step.model_json_schema()
    assert schema["additionalProperties"] is False and "sql" not in json.dumps(schema).lower()
    for fields in ({"analysis": "summary"}, {"analysis": "budget", "budget_wan": 2000}):
        assert missing_text({**DEFAULT_QUERY, **fields}) is None


@pytest.mark.parametrize(("parts", "asked"), [(["這附近近三年漲了多少？"], ["板橋近三年漲了多少？"]), (["甲", "乙"], ["甲", "乙"])])
def test_a_question_that_is_not_split_keeps_its_own_words(monkeypatch, parts, asked):
    seen = []
    monkeypatch.setattr(run.Pin, "ask", lambda self, question: seen.append(question) or {"answer": ""})
    run.answer("split", scripted([TextPart(json.dumps({"questions": parts}))]), "板橋近三年漲了多少？", pin())
    assert seen == asked


def test_the_question_set_is_complete():
    counts = {name: len(run.questions(name)) for name in ("dev", "holdout", "fresh", "third", "single", "guard", "mixed")}
    assert counts == {"dev": 20, "holdout": 20, "fresh": 20, "third": 20, "single": 10, "guard": 32, "mixed": 12}
    for name in ("dev", "holdout", "fresh", "third", "single", "mixed"):
        for question in run.questions(name):
            assert question["parts"] and all(part["any"] for part in question["parts"]), question["id"]
    every = [q["question"] for name in counts for q in run.questions(name)]
    assert len(every) == len(set(every))


def test_an_interrupted_run_continues_where_it_stopped(tmp_path, monkeypatch):
    from evals.agent_designs import models
    asked = []
    monkeypatch.setattr(models, "load", lambda name: FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart("好")])))
    monkeypatch.setattr(run, "service", lambda _: (run_query, lambda: TODAY))
    real = run.answer
    monkeypatch.setattr(run, "answer", lambda design, model, question, at: asked.append(question) or real(design, model, question, at))
    command = ["--design", "tools", "--model", "qwen", "--set", "dev", "--output", str(tmp_path / "out.jsonl"), "--only", "dev-01", "dev-02"]
    assert run.main([*command[:-1]]) == 0 and len(asked) == 1
    assert run.main(command) == 0 and len(asked) == 2
    assert [json.loads(line)["id"] for line in (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()] == ["dev-01", "dev-02"]


DAILY = [{"error": {"details": [{"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}}]


@pytest.mark.parametrize(("failure", "times", "saved", "asked"), [
    (ModelUnavailableError("m", "busy"), 2, 1, 3), (ModelRateLimitError("m", "slow down"), 2, 1, 3),
    (ModelUnavailableError("m", "busy"), 99, 0, run.BUSY_RETRIES + 1),
    (ModelQuotaExceededError("m", "no credit"), 99, 0, 1), (ModelRateLimitError("m", "daily", body=DAILY), 99, 0, 1)])
@pytest.mark.parametrize("design", ["split", "tools"])
def test_a_busy_service_is_not_a_wrong_answer(tmp_path, monkeypatch, design, failure, times, saved, asked):
    from evals.agent_designs import models
    calls, slept = [], []

    def reply(messages, info):
        calls.append(1)
        if len(calls) <= times:
            raise failure
        return ModelResponse(parts=[TextPart(json.dumps({"questions": ["甲"]}) if design == "split" else "好")])
    monkeypatch.setattr(models, "load", lambda name: FunctionModel(reply))
    monkeypatch.setattr(run, "service", lambda _: (run_query, lambda: TODAY))
    monkeypatch.setattr(run.Pin, "ask", lambda self, question: {"answer": ""})
    monkeypatch.setattr(run.time, "sleep", slept.append)
    out = tmp_path / "out.jsonl"
    status = run.main(["--design", design, "--model", "qwen", "--set", "dev", "--output", str(out), "--only", "dev-01"])
    rows = run.saved(out)
    assert (status, len(rows)) == (0 if saved else 1, saved)
    assert len(calls) == asked
    assert [row["busy"] for row in rows] == [2] * saved and len(slept) == len(calls) - 1


@pytest.mark.parametrize(("asked", "analysis", "found"), [
    ("公寓近一年每坪賣多少？", "total_hist", 1), ("這附近的總價大多落在哪裡？", "total_hist", 0),
    ("每坪和總價各多少？", "total_hist", 0), ("公寓近一年每坪賣多少？", "summary", 0),
    ("一整戶的總價通常多少？", "summary", 1), ("每坪和總價各多少？", "summary", 0), ("2000 萬能買到幾成？", "summary", 0)])
def test_a_total_price_and_a_price_per_ping_do_not_answer_each_other(asked, analysis, found):
    done = step("成交總價中位數 550 萬元。", analysis=analysis) | {"question": asked}
    assert len(score.wrong_price([done], split=True)) == found
    assert len(score.wrong_price([done])) == (found if analysis == "total_hist" else 0)   # an unsplit question may name both on purpose
