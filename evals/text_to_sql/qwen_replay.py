"""Record local Qwen replies for the four question sets (3 runs) and let CI replay them.

Replies are recorded at the pydantic-ai model boundary, so a changed prompt, schema, retry feedback or earlier
turn changes the key and asks for a re-record. Usage: python -m evals.text_to_sql.qwen_replay [--accept]
(needs qwen35-server running)
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import io
import json
import sys
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.wrapper import WrapperModel

from app import llm, qwen
from app.llm import ChatFailure
from evals.text_to_sql import run_eval

SETS = ("golden.json", "qwen_checks.json", "qwen_recheck.json", "guard.json")
REPLAY = Path(__file__).with_name("qwen_replay.json")
RUNS = 3
MISSING = "沒有這輪模型輸入的錄製回覆；請在本機 GPU 重新錄製。"


def canonical(text: str) -> str:
    """A JSON reply in one spelling, so a replayed reply and the recorded one key the same follow-up."""
    try:
        return json.dumps(json.loads(text), sort_keys=True, ensure_ascii=False)
    except ValueError:
        return text


def settings() -> str:
    # shortcut: the key covers the request only, so a new model file or llama.cpp build needs a manual re-record.
    return json.dumps(llm.QWEN_SETTINGS, sort_keys=True, ensure_ascii=False)


def key(messages, params) -> str:
    request = {
        "instructions": messages[-1].instructions,
        "parts": [[type(part).__name__, canonical(part.content) if isinstance(part.content, str) else repr(part.content)]
                  for message in messages for part in message.parts if hasattr(part, "content")],
        "output": [params.output_mode, params.output_object.json_schema if params.output_object else None],
    }
    return hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def healthy() -> bool:
    connection = http.client.HTTPConnection("127.0.0.1", 8035, timeout=5)
    try:
        connection.request("GET", "/health")
        return connection.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def score(model: Model | Callable[[], Model]) -> dict[str, list[dict]]:
    """Each set through run_eval. Pass a factory for a model with network clients: tasks run in worker threads."""
    make = (lambda: model) if isinstance(model, Model) else model
    folder = run_eval.GOLDEN.parent
    results = {}
    for name in SETS:
        with (patch.object(run_eval, "GOLDEN", folder / name),
              patch.object(run_eval, "interpret_question", qwen.interpret_local),
              patch.object(qwen, "qwen_model", make),
              contextlib.redirect_stdout(io.StringIO())):
            results[name] = run_eval.run("merge", None)["rows"]
    return results


def replayed(replies: dict) -> Model:
    def answer(messages, info):
        reply = replies.get(key(messages, info.model_request_parameters))
        if reply is None:
            raise ChatFailure(502, MISSING)
        return ModelResponse(parts=[TextPart(reply)])
    # The local model's profile, so the output schema is sent, and keyed, exactly as when recording.
    return FunctionModel(answer, profile=llm.qwen_model().profile)


class Recorder(WrapperModel):
    """Keeps the first reply seen for each request key."""

    def __init__(self, wrapped: Model, replies: dict[str, str]):
        super().__init__(wrapped)
        self.replies = replies

    async def request(self, messages, model_settings, model_request_parameters):
        response = await super().request(messages, model_settings, model_request_parameters)
        text = "".join(part.content for part in response.parts if isinstance(part, TextPart))
        _, prepared = self.prepare_request(model_settings, model_request_parameters)  # the schema as sent
        self.replies.setdefault(key(messages, prepared), canonical(text))
        return response


def _turn_id(row: dict) -> str:
    return f'{row["id"]}#{row["turn"]}'


def _regressed(old: dict | None, must_pass: dict[str, list[str]]) -> list[str]:
    if old is None:
        return []
    return sorted(f"{name}:{turn}" for name, turns in old["must_pass"].items()
                  for turn in set(turns) - set(must_pass.get(name, [])))


def _record(model: Model | Callable[[], Model], old: dict | None) -> tuple[dict, list[str], list[dict[str, list[dict]]]]:
    replies: dict[str, str] = {}
    # Each worker thread wraps its own model: an HTTP client must not cross event loops.
    recorder = Recorder(model, replies) if isinstance(model, Model) else (lambda: Recorder(model(), replies))
    # shortcut: three run_eval runs rather than evaluate(repeat=3), which would need run numbers parsed from case names
    runs = [score(recorder) for _ in range(RUNS)]
    passes: dict[str, dict[str, int]] = {name: {} for name in SETS}
    for run in runs:
        for name, rows in run.items():
            for row in rows:
                passes[name][_turn_id(row)] = passes[name].get(_turn_id(row), 0) + int(row["ok"])
    must_pass = {name: sorted(t for t, c in counts.items() if c == RUNS) for name, counts in passes.items()}
    unstable = {name: sorted(t for t, c in counts.items() if 0 < c < RUNS) for name, counts in passes.items()}
    fixture = {"runs": RUNS, "settings": settings(), "must_pass": must_pass, "unstable": unstable, "replies": replies}
    return fixture, _regressed(old, must_pass), runs


def record(model: Model | Callable[[], Model], old: dict | None) -> tuple[dict, list[str]]:
    fixture, regressed, _ = _record(model, old)
    return fixture, regressed


def _report(fixture: dict, old: dict | None, runs: list[dict[str, list[dict]]], regressed: list[str]) -> None:
    for number, run in enumerate(runs, 1):
        counts = ", ".join(f"{name} {sum(r['ok'] for r in rows)}/{len(rows)}" for name, rows in run.items())
        print(f"run {number}: {counts}")
    unstable = [f"{name}:{turn}" for name, turns in fixture["unstable"].items() for turn in turns]
    print(f"unstable: {', '.join(unstable) or 'none'}")
    print(f"regressed: {', '.join(regressed) or 'none'}")
    new_total = sum(len(turns) for turns in fixture["must_pass"].values())
    old_total = "none" if old is None else sum(len(turns) for turns in old["must_pass"].values())
    print(f"must_pass turns: {new_total} new, {old_total} old")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--accept", action="store_true", help="replace the baseline even if turns regressed")
    args = parser.parse_args(argv)
    if not healthy():
        print("ERROR: qwen35-server is not running on 127.0.0.1:8035; start qwen35-server first.", file=sys.stderr)
        return 2
    old = json.loads(REPLAY.read_text(encoding="utf-8")) if REPLAY.exists() else None
    fixture, regressed, runs = _record(qwen.qwen_model, old)  # the factory: one client per worker thread
    _report(fixture, old, runs, regressed)
    if regressed and not args.accept:
        print(f"baseline kept: {REPLAY} was not written; rerun with --accept to replace it")
        return 1
    REPLAY.write_text(json.dumps(fixture, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {REPLAY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
