"""問答｜模型回覆格式不對只重試一次，逾時、截斷或換成別的模型都算失敗；外部模型在沒有工具與金鑰的環境執行，錯誤原文不外洩。

The pydantic-ai classification layer, offline: retries, error mapping and the Pi transport.
"""
from __future__ import annotations

import json
import socket
import subprocess
import threading
from pathlib import Path

import httpx2
import pytest
from pydantic import BaseModel, ConfigDict
from pydantic_ai import models
from pydantic_ai.exceptions import ModelConnectionError, ModelTimeoutError
from pydantic_ai.messages import ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import FunctionModel

from app import llm
from app.llm import ChatFailure, classify

models.ALLOW_MODEL_REQUESTS = False  # no test may reach a real model


class Out(BaseModel):
    x: int


def scripted(*texts: str):
    """A model that answers each request with the next text and records the user text it was sent."""
    seen: list[list[str]] = []

    def reply(messages, info):
        seen.append([part.content for message in messages for part in message.parts
                     if isinstance(part, UserPromptPart)])
        return ModelResponse(parts=[TextPart(texts[min(len(seen), len(texts)) - 1])])

    return FunctionModel(reply), seen


def test_format_error_retries_once():
    model, seen = scripted("not json", '{"x": 2}')
    assert classify(model, "S", "Q", Out) == Out(x=2) and len(seen) == 2
    model, seen = scripted("not json")
    with pytest.raises(ChatFailure) as error:
        classify(model, "S", "Q", Out)
    assert error.value.status == 502 and len(seen) == 2


def test_check_retries_once_with_its_feedback():
    model, seen = scripted('{"x": 1}', '{"x": 3}')
    # Still unhappy after the retry: the caller's own guards decide then, so no second retry.
    assert classify(model, "S", "Q", Out, check=lambda out: "x 應為 2") == Out(x=3)
    assert len(seen) == 2 and any("x 應為 2" in text for text in seen[1])
    model, seen = scripted('{"x": 1}')
    assert classify(model, "S", "Q", Out, check=lambda out: None) == Out(x=1) and len(seen) == 1
    model, seen = scripted("not json", '{"x": 1}')  # the format retry used the one retry
    assert classify(model, "S", "Q", Out, check=lambda out: "x 應為 2") == Out(x=1) and len(seen) == 2


@pytest.mark.parametrize(("error", "status"), [
    (ModelTimeoutError("m", "timed out"), 504), (ModelConnectionError("m", "refused"), 502),
])
def test_model_errors_map_to_chat_failure(error, status):
    def fail(messages, info):
        raise error

    with pytest.raises(ChatFailure) as caught:
        classify(FunctionModel(fail), "S", "Q", Out, label="本機 Qwen")
    assert caught.value.status == status and str(caught.value).startswith("本機 Qwen")


class Fixed(Model):
    """Answers every request with one response, whatever model name it carries."""

    def __init__(self, response: ModelResponse):
        super().__init__()
        self.response = response

    model_name = "qwen35"
    system = "test"

    async def request(self, messages, model_settings, model_request_parameters):
        return self.response


@pytest.mark.parametrize("reply", [
    ModelResponse(parts=[TextPart('{"x": 1}')], model_name="qwen35", finish_reason="length"),
    ModelResponse(parts=[TextPart('{"x": 1}')], model_name="another-model"),
])
def test_truncated_or_foreign_replies_fail(reply):
    with pytest.raises(ChatFailure) as error:
        classify(Fixed(reply), "S", "Q", Out)
    assert error.value.status == 502


def untitled(schema):
    if isinstance(schema, dict):
        return {key: untitled(value) for key, value in schema.items() if key != "title"}
    return [untitled(value) for value in schema] if isinstance(schema, list) else schema


def test_qwen_request_matches_the_loopback_contract(monkeypatch):
    sent = []

    def server(request):
        sent.append((str(request.url), json.loads(request.content)))
        reply = {"intent": "query", "x": 1}
        return httpx2.Response(200, json={
            "id": "1", "object": "chat.completion", "created": 0, "model": "qwen35",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": json.dumps(reply)}}]})

    real = llm.OpenAICompatibleProvider
    monkeypatch.setattr(llm, "OpenAICompatibleProvider", lambda *args, **kwargs: real(
        *args, **kwargs, http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(server))))
    monkeypatch.setattr(llm, "_local", threading.local())

    class Reply(BaseModel):
        intent: str
        x: int

    with models.override_allow_model_requests(True):
        assert classify(llm.qwen_model(), "SYSTEM", "MESSAGE", Reply) == Reply(intent="query", x=1)
        classify(llm.qwen_model(), "SYSTEM", "MESSAGE", Reply, check=lambda reply: "請修正")
    # Qwen's chat template accepts one system message, first; a retry must not add another (HTTP 500 otherwise).
    assert [message["role"] for message in sent[-1][1]["messages"]] == ["system", "user", "assistant", "user"]
    url, body = sent[0]
    assert url == "http://127.0.0.1:8035/v1/chat/completions"
    assert body["messages"] == [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "MESSAGE"}]
    assert body["response_format"]["type"] == "json_schema"
    sent_schema = body["response_format"]["json_schema"]
    # The schema exactly as pydantic writes it (titles aside): no fields forced to required.
    assert sent_schema["name"] == "Reply" and untitled(sent_schema["schema"]) == untitled(Reply.model_json_schema())
    assert {key: body.get(key) for key in ("model", "seed", "temperature", "presence_penalty", "max_tokens",
                                           "chat_template_kwargs")} == {
        "model": "qwen35", "seed": 42, "temperature": 0.2, "presence_penalty": 0, "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False}}
    assert "max_completion_tokens" not in body and "tools" not in body


def test_pi_model_sends_the_prompt_unchanged_and_flattens_a_retry(monkeypatch):
    sent: list[tuple[str, str]] = []
    replies = iter(['{"x": 5}', "nope", '{"x": 6}'])

    def fake_run_pi(system, message):
        sent.append((system, message))
        return next(replies), {"input": 10, "output": 3}

    monkeypatch.setattr(llm, "run_pi", fake_run_pi)
    assert llm.pi_classify("SYSTEM", "MESSAGE", Out) == Out(x=5)
    assert sent == [("SYSTEM", "MESSAGE")]
    assert llm.pi_classify("SYSTEM", "MESSAGE", Out) == Out(x=6)
    system, message = sent[-1]
    assert system == "SYSTEM" and message.startswith("MESSAGE") and "nope" in message


def pi_events(**assistant) -> bytes:
    message = {"role": "assistant", "provider": llm.PI_PROVIDER, "model": llm.MODEL, "stopReason": "stop",
               "content": [{"type": "text", "text": '{"x": 1}'}], "usage": {"input": 7, "output": 2}, **assistant}
    events = [{"type": "agent_end", "messages": [message]}, {"type": "agent_settled", "aborted": False}]
    return "\n".join(json.dumps(event) for event in events).encode()


def test_pi_stdout_checks_survive_the_move():
    assert llm.pi_text(pi_events()) == ('{"x": 1}', {"input": 7, "output": 2})
    for bad in ({"model": "other"}, {"stopReason": "length"}, {"content": []}):
        with pytest.raises(ChatFailure):
            llm.pi_text(pi_events(**bad))


# Ported from the removed P0a service tests: the Pi subprocess contract and its error mapping.
SENTINEL = "SENTINEL UPSTREAM ERROR"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    x: int


def pi_assistant(text, **overrides):
    message = {"role": "assistant", "provider": llm.PI_PROVIDER, "model": llm.MODEL, "stopReason": "stop",
               "content": [{"type": "text", "text": text}], "usage": {"input": 812, "output": 9}}
    return message | overrides


def pi_run(message, *, settled=True, aborted=False, agent_end=True):
    out = [{"type": "agent_start"}, {"type": "message_end", "message": message}]
    if agent_end:
        out.append({"type": "agent_end", "messages": [{"role": "user", "content": "q"}, message]})
    if settled:
        out.append({"type": "agent_settled", "aborted": aborted})
    return out


def jsonl(items) -> bytes:
    return "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items).encode()


class FakePi:
    """Stands in for subprocess.run; each call consumes one outcome (exception or (returncode, stdout))."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, args, **kwargs):
        self.calls.append((args, kwargs))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        returncode, stdout = outcome
        return subprocess.CompletedProcess(args, returncode, stdout=stdout)


def test_pi_runs_sandboxed_without_secrets_or_network(monkeypatch):
    for flag in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.setenv(flag, "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "unused-tracing-key")
    for name in llm.PI_SECRET_ENV:
        monkeypatch.setenv(name, "must-not-reach-pi")
    connections = []

    def reject_connection(_, address):
        connections.append(address)
        raise AssertionError("Unexpected real network connection")

    monkeypatch.setattr(socket.socket, "connect", reject_connection)
    # An unsettled failed attempt earlier in the same stdout is ignored; only the final settled run counts.
    stdout = jsonl(pi_run(pi_assistant("", stopReason="error"), settled=False)) + jsonl(pi_run(pi_assistant('{"x": 1}')))
    fake = FakePi((0, stdout))
    monkeypatch.setattr(llm.subprocess, "run", fake)
    assert llm.pi_classify("SYSTEM", "MESSAGE", Strict) == Strict(x=1)
    assert connections == [] and len(fake.calls) == 1
    args, kwargs = fake.calls[0]
    assert args[:2] == ["pi", "-p"] and args[-1] == "MESSAGE"
    assert args[args.index("--system-prompt") + 1] == "SYSTEM"
    for flag, value in (("--mode", "json"), ("--provider", llm.PI_PROVIDER), ("--model", llm.MODEL),
                        ("--thinking", "off")):
        assert args[args.index(flag) + 1] == value
    assert {"--no-session", "--no-tools", "--no-extensions", "--no-mcp", "--no-skills",
            "--no-prompt-templates", "--no-context-files", "--no-approve"} <= set(args)
    assert set(kwargs) == {"cwd", "env", "shell", "stdin", "stdout", "stderr", "timeout", "check"}
    assert kwargs["shell"] is False and kwargs["check"] is False
    assert kwargs["stdin"] is subprocess.DEVNULL and kwargs["stderr"] is subprocess.DEVNULL
    assert kwargs["stdout"] is subprocess.PIPE and kwargs["timeout"] == llm.PI_TIMEOUT_SECONDS == 45.0
    assert not set(llm.PI_SECRET_ENV) & set(kwargs["env"])
    assert Path(kwargs["cwd"]) != Path(__file__).resolve().parents[1] and not Path(kwargs["cwd"]).exists()


@pytest.mark.parametrize(("outcome", "status"), [
    (subprocess.TimeoutExpired(["pi"], llm.PI_TIMEOUT_SECONDS), 504),
    (FileNotFoundError(SENTINEL), 503),
    (PermissionError(SENTINEL), 502),
    ((1, SENTINEL.encode()), 502),
    ((0, b"\xff\n"), 502),
    ((0, f"{SENTINEL}\n".encode()), 502),
    ((0, b""), 502),
    ((0, jsonl(["not an object"])), 502),
    ((0, jsonl(pi_run(pi_assistant("{}"), agent_end=False))), 502),
    ((0, jsonl(pi_run(pi_assistant("{}"), settled=False))), 502),
    ((0, jsonl(pi_run(pi_assistant("{}"), aborted=True))), 502),
    ((0, jsonl(pi_run(pi_assistant("{}"), agent_end=False)[:1])), 502),
    ((0, jsonl(pi_run(pi_assistant("{}", provider="openai")))), 502),
    ((0, jsonl(pi_run(pi_assistant("{}", model="gpt-5")))), 502),
    ((0, jsonl(pi_run(pi_assistant("{}", stopReason="length")))), 502),
    ((0, jsonl(pi_run(pi_assistant("{}", content=[])))), 502),
    ((0, jsonl(pi_run(pi_assistant(SENTINEL)))), 502),
    ((0, jsonl(pi_run(pi_assistant(json.dumps({"x": 1, "y": SENTINEL}))))), 502),
    ((0, jsonl(pi_run(pi_assistant(json.dumps({"x": "1"}))))), 502),
])
def test_pi_failures_map_to_status_without_leaking(monkeypatch, caplog, outcome, status):
    caplog.set_level("INFO", logger="uvicorn.error")
    monkeypatch.setattr(llm.subprocess, "run", FakePi(outcome, outcome))  # a reply that fails the schema is retried once
    with pytest.raises(ChatFailure) as error:
        llm.pi_classify("SYSTEM", "MESSAGE", Strict)
    assert error.value.status == status and SENTINEL not in str(error.value)
    assert SENTINEL not in caplog.text and "pi classify status=" in caplog.text
