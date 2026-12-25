"""Score question understanding on golden.json with the real model. Questions go to OpenAI through Pi.

CLI: python -m evals.text_to_sql.run_eval --output NEW_JSON [--mode merge|reguess] [--only singles|dialogues]
merge: what the app does. The model returns only the fields to change and the program keeps the state.
reguess: the comparison. No saved state; the model rereads the whole dialogue and returns every field each turn.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import EvaluatorContext

from app.analysis_chat import DEFAULT_QUERY, PATCH_SCHEMA, PROMPT, Patch, interpret_question, merge
from app.llm import MODEL, ChatFailure, pi_classify

GOLDEN = Path(__file__).with_name("golden.json")
def _swap(text: str, *pairs: tuple[str, str]) -> str:
    for before, after in pairs:
        if text.count(before) != 1:
            raise ValueError("PROMPT changed: update the reguess wording")
        text = text.replace(before, after)
    return text


# The same prompt with the "only what changed" instructions turned into "everything so far", so the comparison is fair.
REGUESS = _swap(
    PROMPT,
    ("你只輸出這一句話要改的查詢條件", "訊息是到目前為止的整段對話。你輸出回答最後一句時，目前有效的完整查詢條件，包含前面說過而且沒有被改掉的條件"),
    ("沒有提到的欄位一律回傳 null，代表沿用目前條件。", "整段對話都沒有提到的欄位才回傳 null，代表用預設值（從 2017 年起、三種屋型、1000 公尺）。最後一句超出範圍時，intent 填 unsupported。"),
    ("換了要問的事才填，只調整期間、屋型、半徑或物件條件時填 null。", "填目前要問的事；最後一句只調整條件時，沿用前面問的事。"),
)


def reguess(history: list[str]) -> Patch:
    lines = "\n".join(f"第 {i} 句：{text}" for i, text in enumerate(history, 1))
    return pi_classify(REGUESS, f"問題：\n{lines}\n{PATCH_SCHEMA}", Patch)


def verdict(expect: dict, gold: dict, patch: Patch, state: dict, any_reason: bool = False) -> dict:
    """`wrong` lists every query field that differs from the expected state after this turn. `any_reason` (guard.json)
    accepts a refusal whatever its reason: the reason only picks the wording."""
    wrong = [field for field in gold if state[field] != gold[field]]
    intent_ok = patch.intent == expect["intent"] and (patch.intent == "query" or any_reason or patch.reason == expect["reason"])
    return {"ok": intent_ok and not wrong, "intent": patch.intent, "reason": patch.reason, "wrong": wrong,
            "got": {field: state[field] for field in wrong}}


def dataset(mode: str, only: str | None) -> Dataset:
    """One case per single question or dialogue of GOLDEN; the JSON file stays the source of truth."""
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    groups = []
    if only != "dialogues" and mode == "merge":   # a single question has no state to lose, so reguess adds nothing
        groups += [(case["id"], [case]) for case in golden["singles"]]
    if only != "singles":
        groups += [(d["id"], d["turns"]) for d in golden["dialogues"]]
    return Dataset(name=GOLDEN.stem, cases=[Case(name=name, inputs={"id": name, "turns": turns,
                                                                        "any_reason": golden.get("any_reason", False)}) for name, turns in groups],
                   evaluators=[every_turn, turn_accuracy])


def every_turn(ctx: EvaluatorContext) -> bool:
    return all(row["ok"] for row in ctx.output)


def turn_accuracy(ctx: EvaluatorContext) -> float:
    return sum(row["ok"] for row in ctx.output) / len(ctx.output)


def conversation(mode: str):
    def task(inputs: dict) -> list[dict]:
        # As in the app, a wrong turn carries over: later turns start from the state the model really produced.
        rows, state, gold, history = [], dict(DEFAULT_QUERY), dict(DEFAULT_QUERY), []
        for number, turn in enumerate(inputs["turns"], 1):
            history.append(turn["question"])
            gold = {**gold, **turn["expect"].get("query", {})}
            try:
                if mode == "merge":
                    patch = interpret_question(turn["question"], None if number == 1 else state)
                    base = state
                else:
                    patch = reguess(history)
                    base = DEFAULT_QUERY
                if patch.intent == "query":
                    state = merge(base, patch)[0]
                result = verdict(turn["expect"], gold, patch, state, inputs["any_reason"])
            except ChatFailure as error:
                result = {"ok": False, "error": str(error), "wrong": [], "got": {}, "reason": None}
            rows.append({"id": inputs["id"], "turn": number, "question": turn["question"], **result})
        return rows
    return task


def run(mode: str, only: str | None) -> dict:
    # One case at a time: the local model serves one request at a time, and a dialogue's turns depend on each other.
    report = dataset(mode, only).evaluate_sync(conversation(mode), max_concurrency=1, progress=False)
    if report.failures:  # a crashed task is a bug, never a score
        raise RuntimeError(f"evaluation task failed: {[failure.name for failure in report.failures]}")
    rows = [row for case in report.cases for row in case.output]
    for row in rows:
        note = row.get("error") or row["got"] or row["reason"] or ""
        print(f"{'ok  ' if row['ok'] else 'MISS'} {row['id']} #{row['turn']} {note}", flush=True)
    return {"model": MODEL, "mode": mode, "n": len(rows), "ok": sum(r["ok"] for r in rows), "rows": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="new JSON file; an existing file is never replaced")
    parser.add_argument("--mode", choices=("merge", "reguess"), default="merge")
    parser.add_argument("--only", choices=("singles", "dialogues"))
    args = parser.parse_args(argv)
    if args.output.exists():
        print("ERROR: output already exists", file=sys.stderr)
        return 1
    result = run(args.mode, args.only)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{result['ok']}/{result['n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
