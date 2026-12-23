"""問答｜每一輪問答只留最後一次評分，也只能評有紀錄的那一輪；格式不對或跨站的請求會拒絕，回饋文字不寫進 log。

Thumbs up/down on a pin-chat turn: one row per recorded turn, the last rating wins, bad bodies are refused.
"""
from __future__ import annotations

import json
import os
import sqlite3
import stat
from contextlib import closing

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from app.chat_trace import ChatTrace
from test_analysis_chat import LAT, LON, client
from test_chat_trace import local_chat
from test_p0b_service import ORIGIN

CODES = ("wrong_numbers", "misunderstood", "bad_chart", "wrongly_refused", "slow")


def feedback_rows(path) -> list[tuple]:
    with closing(sqlite3.connect(path)) as db:
        return db.execute("SELECT thread_id, turn, rating, reasons, comment FROM feedback ORDER BY id").fetchall()


def post(session, **body):
    return session.post("/api/feedback", headers=ORIGIN, json=body)


@pytest.fixture
def asked(monkeypatch, tmp_path):
    """A served chat with one answered, traced turn: (session, trace path, thread_id)."""
    chat, path = local_chat(monkeypatch, tmp_path, analysis="summary", months=12)
    with client(tmp_path / "world", chat) as session:
        reply = session.post("/api/ask", headers=ORIGIN,
                             json={"question": "最近一年房價", "longitude": LON, "latitude": LAT})
        assert reply.status_code == 200 and reply.json()["turn"] == 1
        yield session, path, reply.json()["thread_id"]


def test_a_rating_is_saved_once_per_turn_and_the_last_one_wins(asked):
    session, path, thread = asked
    down = post(session, thread_id=thread, turn=1, rating="down", reasons=["slow", "wrong_numbers", "slow"],
                comment="  數字怪  ")
    assert (down.status_code, down.json()) == (200, {"status": "saved"})
    assert feedback_rows(path) == [(thread, 1, "down", '["slow", "wrong_numbers"]', "數字怪")]
    assert post(session, thread_id=thread, turn=1, rating="up").status_code == 200
    assert feedback_rows(path) == [(thread, 1, "up", "[]", "")]


def test_only_a_recorded_turn_can_be_rated(asked):
    session, path, thread = asked
    for body in ({"thread_id": thread, "turn": 2}, {"thread_id": "0" * 32, "turn": 1}):
        response = post(session, rating="down", **body)
        assert (response.status_code, response.json()["detail"]) == (404, "找不到這一輪問答。")
    assert feedback_rows(path) == []


@pytest.mark.parametrize("change", [
    {"rating": "meh"}, {"reasons": ["other"]}, {"reasons": [*CODES, "slow"]},
    {"comment": " " + "字" * 501 + " "}, {"turn": 0}, {"turn": True}, {"turn": 2**31}, {"turn": 2**63},
    {"thread_id": "a" * 65}, {"thread_id": ""},
    {"rating": "up", "reasons": ["slow"]}, {"rating": "up", "comment": "好"}, {"extra": 1},
])
def test_bad_bodies_are_refused(asked, change):
    session, path, thread = asked
    assert post(session, **{"thread_id": thread, "turn": 1, "rating": "down", **change}).status_code == 422
    assert feedback_rows(path) == []


def test_cross_origin_and_non_json_are_refused(asked):
    session, path, thread = asked
    body = {"thread_id": thread, "turn": 1, "rating": "up"}
    assert session.post("/api/feedback", headers={"Origin": "https://evil.invalid"}, json=body).status_code == 403
    assert session.post("/api/feedback", headers={**ORIGIN, "Content-Type": "text/plain"},
                        content=json.dumps(body)).status_code in (415, 422)  # FastAPI may refuse the body first
    assert feedback_rows(path) == []


def test_a_failed_write_is_reported_and_its_text_never_logged(asked, monkeypatch, caplog):
    session, path, thread = asked

    def locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr("app.chat_trace.sqlite3.connect", locked)
    response = post(session, thread_id=thread, turn=1, rating="down", comment="秘密的抱怨")
    assert (response.status_code, response.json()["detail"]) == (503, "回饋暫時無法儲存。")
    assert "秘密的抱怨" not in caplog.text


def test_without_a_trace_there_is_no_feedback(tmp_path):
    with client(tmp_path, None) as session:
        response = post(session, thread_id="t", turn=1, rating="up")
    assert (response.status_code, response.json()["detail"]) == (503, "尚未設定回饋。")


def test_an_older_trace_file_gains_the_feedback_table_and_stays_private(tmp_path):
    path = tmp_path / "chat_traces.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE turns (id INTEGER PRIMARY KEY, at TEXT NOT NULL, thread_id TEXT NOT NULL, "
                   "turn INTEGER, question TEXT NOT NULL)")
        db.execute("INSERT INTO turns (at, thread_id, turn, question) VALUES ('2026-12-17', 't', 1, 'q')")
    os.chmod(path, 0o644)
    trace = ChatTrace(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert trace.feedback("t", 1, "down", ["slow"], "") is True
    assert trace.feedback("t", 2, "down", [], "") is False
    assert feedback_rows(path) == [("t", 1, "down", '["slow"]', "")]


def test_a_dropped_thread_never_reuses_its_turn_keys(monkeypatch, tmp_path):
    monkeypatch.setattr("app.analysis_chat.MAX_THREADS", 1)
    chat, path = local_chat(monkeypatch, tmp_path, analysis="summary", months=12)
    first = chat.ask(None, "最近一年房價", LON, LAT)
    chat.ask(None, "最近一年房價", LON, LAT)  # drops the first thread
    again = chat.ask(first["thread_id"], "最近一年房價", LON, LAT)
    assert again["thread_id"] != first["thread_id"] and again["turn"] == 1
    with closing(sqlite3.connect(path)) as db:
        keys = db.execute("SELECT thread_id, turn FROM turns").fetchall()
    assert len(keys) == len(set(keys)) == 3  # so a rating can only ever land on one answer


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(turn=st.one_of(st.integers(), st.booleans(), st.floats(allow_nan=False, allow_infinity=False)))
def test_any_turn_value_gets_a_clean_answer(asked, turn):
    session, path, thread = asked
    status = post(session, thread_id=thread, turn=turn, rating="up").status_code
    valid = type(turn) is int and 1 <= turn <= 2**31 - 1
    assert status == ((200 if turn == 1 else 404) if valid else 422)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(reasons=st.lists(st.sampled_from((*CODES, "other")), max_size=7), comment=st.text(max_size=520))
def test_any_thumbs_down_is_refused_or_stored_normalized(asked, reasons, comment):
    session, path, thread = asked
    response = post(session, thread_id=thread, turn=1, rating="down", reasons=reasons, comment=comment)
    if "other" in reasons or len(reasons) > 5 or len(comment.strip()) > 500:
        assert response.status_code == 422
        assert len(feedback_rows(path)) <= 1
    else:
        assert response.status_code == 200
        stored = json.dumps(sorted(set(reasons)), ensure_ascii=False)
        assert feedback_rows(path) == [(thread, 1, "down", stored, comment.strip())]
