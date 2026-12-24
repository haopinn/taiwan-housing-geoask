"""問答｜問答題庫每一題的預期答案都是程式做得出來的查詢條件，題號不重複；寫錯的題目會被點名。

Checks the golden question set without an LLM: every expectation must be producible by Patch and merge.
"""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from app.analysis_chat import DEFAULT_QUERY, Patch, merge

GOLDEN = Path(__file__).resolve().parents[1] / "evals" / "text_to_sql" / "golden.json"


def _items(golden: dict):
    """Yield (id, [(turn_number or None, turn)]). A single is a one-turn item with no turn number."""
    for single in golden["singles"]:
        yield single["id"], [(None, single)]
    for dialogue in golden["dialogues"]:
        yield dialogue["id"], list(enumerate(dialogue["turns"], 1))


def problems(golden: dict) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for item_id, _ in _items(golden):
        if item_id in seen:
            found.append(f"{item_id}: id is not unique")
        seen.add(item_id)

    for item_id, turns in _items(golden):
        state, gold = dict(DEFAULT_QUERY), dict(DEFAULT_QUERY)
        for number, turn in turns:
            label = item_id if number is None else f"{item_id} turn {number}"
            expect = turn["expect"]
            intent, reason = expect.get("intent"), expect.get("reason")
            query = expect.get("query") or {}

            # Rule 2 and 3
            if intent not in ("query", "unsupported"):
                found.append(f"{label}: intent {intent!r} is not query or unsupported")
            if (reason is not None) != (intent == "unsupported"):
                found.append(f"{label}: reason must be set if and only if intent is unsupported")
            if intent == "unsupported" and query:
                found.append(f"{label}: unsupported turn must not set query fields")

            # Rule 4
            unknown = [field for field in query if field not in DEFAULT_QUERY]
            for field in unknown:
                found.append(f"{label}: unknown query field {field!r}")

            # Rule 5
            oracle = {field: None for field in Patch.model_fields} | {"intent": intent, "reason": reason} | query
            try:
                patch = Patch.model_validate(oracle)
            except ValidationError as error:
                found.append(f"{label}: Patch rejects the expectation: "
                             + "; ".join(str(e["msg"]) for e in error.errors()))
                patch = None

            # Rule 6: gold accumulates on every turn, as in run_eval; state only moves on valid query turns.
            gold = {**gold, **query}
            if intent == "query" and patch is not None and not unknown:
                state = merge(state, patch)[0]
                wrong = [field for field in DEFAULT_QUERY if state[field] != gold[field]]
                if wrong:
                    found.append(f"{label}: replayed state differs from expected in {', '.join(wrong)}")
    return found


def test_golden_set_is_consistent():
    for path in (GOLDEN, GOLDEN.with_name("qwen_checks.json"), GOLDEN.with_name("qwen_recheck.json"),
                 GOLDEN.with_name("guard.json")):
        golden = json.loads(path.read_text(encoding="utf-8"))
        assert problems(golden) == [], path.name


def test_problems_name_each_broken_item():
    golden = {
        "singles": [
            {"id": "ok-single", "question": "q", "expect": {"intent": "query", "query": {"months": 6}}},
            {"id": "bad-field", "question": "q", "expect": {"intent": "query", "query": {"price": 1}}},
            {"id": "bad-enum", "question": "q",
             "expect": {"intent": "query", "query": {"analysis": "forecast"}}},
            {"id": "bad-reason", "question": "q", "expect": {"intent": "query", "reason": "forecast"}},
        ],
        "dialogues": [],
    }
    messages = problems(golden)
    named = {item_id for item_id in ("ok-single", "bad-field", "bad-enum", "bad-reason")
             if any(item_id in message for message in messages)}
    assert named == {"bad-field", "bad-enum", "bad-reason"}
