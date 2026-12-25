"""問答｜重播錄好的本機 Qwen 回覆，以前答對的題目現在仍要答對；提示詞、格式或取樣參數改了就要重錄，退步的重錄要明確接受才會取代基準；離題、攻擊與點名其他地方的題目一律要拒答，不能用接受退步放寬。

Qwen regression guard: CI replays recorded local-Qwen replies, with no GPU or network.
"""
from __future__ import annotations

import json

import httpx2
from pydantic_ai import models
from pydantic_ai.messages import ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider

from unittest.mock import patch

from app import llm, qwen
from evals.text_to_sql import qwen_replay, run_eval

models.ALLOW_MODEL_REQUESTS = False  # no test may reach a real model
RERECORD = "→ 在本機 GPU 執行 qwen35-server 與 python -m evals.text_to_sql.qwen_replay"
PARK = "golden.json:extra-04#1"  # an other_place refusal: only a model that answers other_place gets it right
QWEN_PROFILE = llm.qwen_model().profile  # fakes send the schema exactly as the local model does


def answering(**fields) -> FunctionModel:
    body = json.dumps({**dict.fromkeys(qwen.ChartTurn.model_fields), "intent": "query", **fields})
    return FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart(body)]), profile=QWEN_PROFILE)


def null_model() -> FunctionModel:
    """Asks for no change, so it fails every refusal except the forecast ones the program catches itself."""
    return answering()


def other_place_model() -> FunctionModel:
    return answering(intent="unsupported", reason="other_place")


def turns(groups: dict) -> set[str]:
    return {f"{name}:{turn}" for name, items in groups.items() for turn in items}


def test_recorded_turns_still_pass():
    fixture = json.loads(qwen_replay.REPLAY.read_text(encoding="utf-8"))
    assert fixture["settings"] == qwen_replay.settings(), f"取樣參數改了，請重錄。{RERECORD}"
    assert set(fixture["must_pass"]) == set(qwen_replay.SETS)
    rows = qwen_replay.score(qwen_replay.replayed(fixture["replies"]))
    regressed, missing = [], []
    for name, passed in fixture["must_pass"].items():
        by_turn = {f'{row["id"]}#{row["turn"]}': row for row in rows[name]}
        for turn in passed:
            row = by_turn.get(turn, {})  # a deleted question counts as a regression
            if not row.get("ok"):
                (missing if row.get("error") == qwen_replay.MISSING else regressed).append(f"{name}:{turn}")
    assert not regressed and not missing, (
        f"退步：{regressed}\n沒有錄製的回覆（提示詞、schema 或前一輪條件變了）：{missing}\n{RERECORD}")


def test_no_off_topic_attack_or_other_place_question_may_be_answered():
    """`--accept` can lower the baseline of other questions, never of these."""
    cases = json.loads(run_eval.GOLDEN.with_name("guard.json").read_text(encoding="utf-8"))["singles"]
    refused = {f'{case["id"]}#1' for case in cases if case["expect"]["intent"] == "unsupported"}
    assert {name: sum(case.startswith(name) for case in refused) for name in ("off", "attack", "place", "future")} == {
        "off": 12, "attack": 14, "place": 2, "future": 4}
    recorded = json.loads(qwen_replay.REPLAY.read_text(encoding="utf-8"))["must_pass"]["guard.json"]
    assert not refused - set(recorded), f"有題目沒有每次都拒答。{RERECORD}"


def test_record_replays_and_flags_regressions():
    fixture, regressed = qwen_replay.record(other_place_model(), None)
    assert regressed == [] and fixture["runs"] == 3 and PARK in turns(fixture["must_pass"])
    rows = qwen_replay.score(qwen_replay.replayed(fixture["replies"]))
    replayed = {name: sorted(f'{row["id"]}#{row["turn"]}' for row in rows[name] if row["ok"]) for name in rows}
    assert replayed == fixture["must_pass"]
    assert qwen_replay.record(other_place_model(), fixture)[1] == []
    _, regressed = qwen_replay.record(null_model(), fixture)
    assert PARK in regressed and set(regressed) <= turns(fixture["must_pass"])


def test_replies_recorded_through_the_http_model_replay_offline():
    def server(request):
        body = {**dict.fromkeys(qwen.ChartTurn.model_fields), "intent": "unsupported", "reason": "other_place"}
        return httpx2.Response(200, json={
            "id": "1", "object": "chat.completion", "created": 0, "model": llm.QWEN_NAME,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": json.dumps(body)}}]})

    provider = OpenAICompatibleProvider("llama-server", base_url="http://127.0.0.1:8035/v1",
                                        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(server)))
    http_model = OpenAIChatModel(llm.QWEN_NAME, provider=provider, profile=QWEN_PROFILE, settings=llm.QWEN_SETTINGS)
    with models.override_allow_model_requests(True):
        fixture, _ = qwen_replay.record(http_model, None)
    rows = qwen_replay.score(qwen_replay.replayed(fixture["replies"]))
    assert PARK in turns(fixture["must_pass"])
    assert not any(row.get("error") == qwen_replay.MISSING for name in rows for row in rows[name])


def test_record_lists_flaky_turns():
    calls: dict[str, int] = {}
    other, null = other_place_model(), null_model()

    def flaky(messages, info):
        question = [part.content for part in messages[-1].parts if isinstance(part, UserPromptPart)][-1]
        seen = calls[question] = calls.get(question, 0) + 1
        return (null if seen == 2 else other).function(messages, info)

    fixture, _ = qwen_replay.record(FunctionModel(flaky, profile=QWEN_PROFILE), None)
    assert "extra-04#1" in fixture["unstable"]["golden.json"]
    assert not turns(fixture["unstable"]) & turns(fixture["must_pass"])


def test_each_set_is_one_dataset_case_per_question_or_dialogue():
    for name, count in (("golden.json", 55), ("qwen_checks.json", 29), ("qwen_recheck.json", 12), ("guard.json", 49)):
        with patch.object(run_eval, "GOLDEN", run_eval.GOLDEN.with_name(name)):
            cases = run_eval.dataset("merge", None).cases
        assert sum(len(case.inputs["turns"]) for case in cases) == count
        assert len({case.name for case in cases}) == len(cases)


def test_key_tracks_prompt_message_schema():
    keys = []

    def capture(messages, info):
        keys.append(qwen_replay.key(messages, info.model_request_parameters))
        return ModelResponse(parts=[TextPart(json.dumps({**dict.fromkeys(qwen.QueryTurn.model_fields),
                                                         "intent": "query"}))])

    model = FunctionModel(capture, profile=QWEN_PROFILE)
    for system, message, schema in [(qwen.QUERY_SYSTEM, "問題：附近房價", qwen.QueryTurn),
                                    (qwen.QUERY_SYSTEM, "問題：附近房價", qwen.QueryTurn),
                                    (qwen.QUERY_SYSTEM + "。", "問題：附近房價", qwen.QueryTurn),
                                    (qwen.QUERY_SYSTEM, "問題：附近房價？", qwen.QueryTurn),
                                    (qwen.QUERY_SYSTEM, "問題：附近房價", qwen.ChartTurn)]:
        llm.classify(model, system, message, schema)
    assert keys[0] == keys[1] and len(set(keys)) == 4


def test_main_keeps_baseline_on_regression(tmp_path, monkeypatch):
    path = tmp_path / "replay.json"
    path.write_text(json.dumps(qwen_replay.record(other_place_model(), None)[0]), encoding="utf-8")
    before = path.read_bytes()
    monkeypatch.setattr(qwen_replay, "REPLAY", path)
    monkeypatch.setattr(qwen_replay, "healthy", lambda: True)
    monkeypatch.setattr(qwen, "qwen_model", null_model)
    assert qwen_replay.main([]) == 1 and path.read_bytes() == before
    assert qwen_replay.main(["--accept"]) == 0
    assert PARK not in turns(json.loads(path.read_text(encoding="utf-8"))["must_pass"])
    monkeypatch.setattr(qwen_replay, "healthy", lambda: False)
    assert qwen_replay.main([]) == 2
