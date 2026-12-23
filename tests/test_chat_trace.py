"""問答｜每一輪問答都留下問題、模型訊息、步驟與 SQL，失敗的也留；紀錄寫入失敗時仍照常回答。

The local chat trace: one row per turn, failures included, and a broken trace never breaks an answer.
"""
from __future__ import annotations

import json
import sqlite3
import stat
from contextlib import closing

import pytest
from pydantic_ai import models
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from app import qwen
from app.analysis_chat import Conversation
from app.chat_trace import ChatTrace
from app.llm import ChatFailure
from test_analysis_chat import LAT, LON, TODAY, run_query

models.ALLOW_MODEL_REQUESTS = False


def rows(path) -> list[dict]:
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute("SELECT * FROM turns ORDER BY id")]


def local_chat(monkeypatch, tmp_path, **fields):
    body = json.dumps({**dict.fromkeys(qwen.QueryTurn.model_fields), "intent": "query", **fields})
    monkeypatch.setattr(qwen, "qwen_model", lambda: FunctionModel(lambda m, i: ModelResponse(parts=[TextPart(body)])))
    trace = ChatTrace(tmp_path / "p0b" / "chat_traces.sqlite")
    return Conversation(qwen.interpret_local, run_query, lambda: TODAY, model=qwen.MODEL, trace=trace), trace.path


def test_an_answered_turn_keeps_question_pin_model_messages_steps_and_sql(monkeypatch, tmp_path):
    chat, path = local_chat(monkeypatch, tmp_path, analysis="summary", months=12)
    reply = chat.ask(None, "這附近最近一年的房價和成交量是多少？", LON, LAT)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    [row] = rows(path)
    assert (row["thread_id"], row["turn"], row["model"], row["status"]) == (reply["thread_id"], 1, qwen.MODEL, "answered")
    assert row["question"] == "這附近最近一年的房價和成交量是多少？" and (row["longitude"], row["latitude"]) == (LON, LAT)
    assert json.loads(row["query"]) == reply["query"] and json.loads(row["patch"])["analysis"] == "summary"
    assert [step["node"] for step in json.loads(row["steps"])] == ["interpret", "merge", "query", "respond"]
    messages = json.loads(row["model_messages"])
    assert [message["kind"] for message in messages] == ["request", "response"]
    assert '"months": 12' in messages[1]["parts"][0]["content"]
    sql = json.loads(row["sql"])
    assert sql and all({"name", "sql", "params"} <= set(entry) for entry in sql)
    assert row["answer"] == reply["answer"] and row["error"] is None


def test_a_failed_turn_is_kept_with_its_error(monkeypatch, tmp_path):
    chat, path = local_chat(monkeypatch, tmp_path, analysis="summary")
    with pytest.raises(ChatFailure):
        chat.ask(None, "改成八百公尺", LON, LAT)
    [row] = rows(path)
    assert row["status"] == "failed" and row["error"].startswith("422 ") and row["question"] == "改成八百公尺"
    assert json.loads(row["model_messages"])  # the model was asked before the question was refused


def test_a_broken_trace_never_breaks_the_answer(monkeypatch, tmp_path, caplog):
    chat, path = local_chat(monkeypatch, tmp_path, analysis="summary", months=12)

    def locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr("app.chat_trace.sqlite3.connect", locked)
    assert chat.ask(None, "最近一年房價", LON, LAT)["status"] == "answered"
    assert "chat trace write failed: OperationalError" in caplog.text and "最近一年" not in caplog.text
