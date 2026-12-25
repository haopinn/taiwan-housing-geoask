"""One structured-output model call for P0b classification, through pydantic-ai.

Local Qwen is reached over loopback (`qwen_model`); Luna goes through the Pi CLI (`PiModel`).
The model only classifies: it never sees tools, never writes SQL, and its reply is validated against a schema.
"""
from __future__ import annotations

import os

# A private loopback service makes no update calls and prints no banner.
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

import json  # noqa: E402
import logging  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable  # noqa: E402
from typing import TypeVar  # noqa: E402

from pydantic import BaseModel  # noqa: E402
from pydantic_ai import Agent, ModelRetry, RunContext  # noqa: E402
from pydantic_ai.exceptions import (  # noqa: E402
    ModelAPIError, ModelRequestTimeout, ModelTimeoutError, UnexpectedModelBehavior,
)
from pydantic_ai.messages import ModelResponse, RequestUsage, TextPart, UserPromptPart  # noqa: E402
from pydantic_ai.models import Model  # noqa: E402
from pydantic_ai.models.openai import OpenAIChatModel  # noqa: E402
from pydantic_ai.output import NativeOutput, PromptedOutput  # noqa: E402
from pydantic_ai.profiles import merge_profile  # noqa: E402
from pydantic_ai.profiles.openai import OpenAIModelProfile  # noqa: E402
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider  # noqa: E402
from pydantic_ai.settings import ModelSettings  # noqa: E402

ModelT = TypeVar("ModelT", bound=BaseModel)
MODEL = "gpt-6-luna"
PI_PROVIDER = "openai-codex"
PI_TIMEOUT_SECONDS = 45.0
PI_SECRET_ENV = ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_CODEX_API_KEY")
logger = logging.getLogger("uvicorn.error")
QWEN_NAME = "qwen35"
QWEN_SETTINGS = ModelSettings(
    temperature=0.2, presence_penalty=0, seed=42, max_tokens=512, timeout=45,
    max_retries=0,  # fail fast like the old client: the SDK would otherwise retry a dead server twice
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},  # the shared profile drops `thinking`
)
_local = threading.local()


class ChatFailure(Exception):
    def __init__(self, status: int, message: str):
        self.status = status
        super().__init__(message)


def qwen_model() -> Model:
    """The loopback qwen35-server, one client per thread: `run_sync` keeps one event loop per thread."""
    if not hasattr(_local, "qwen"):
        provider = OpenAICompatibleProvider("llama-server", base_url="http://127.0.0.1:8035/v1")
        # llama-server reads `max_tokens`; the shared profile would send `max_completion_tokens`.
        profile = merge_profile(provider.model_profile(QWEN_NAME),
                                OpenAIModelProfile(openai_chat_supports_max_completion_tokens=False))
        _local.qwen = OpenAIChatModel(QWEN_NAME, provider=provider, profile=profile, settings=QWEN_SETTINGS)
    return _local.qwen


def classify(model: Model, system: str, message: str, schema: type[ModelT], *,
             check: Callable[[ModelT], str | None] | None = None, label: str = "模型",
             timeout: float | None = None) -> ModelT:
    """Ask `model` for one `schema` object.

    A reply that fails the schema is retried once. `check` may return feedback for one more try on the first
    attempt only; after that the caller's own guards decide. Errors become `ChatFailure` without the question
    or the reply in the message.
    """
    native = model.profile.get("supports_json_schema_output", False)
    # strict=False sends the schema as pydantic writes it. The strict transform makes every optional field required,
    # and with that grammar Qwen left chart.stat empty for "平均" (2026-12-15 parity run). Replies are still validated.
    output = (NativeOutput(schema, name=schema.__name__, strict=False, template=False) if native
              else PromptedOutput(schema, template=False))  # the prompts already carry the schema
    # No framing announcement: our prompts use no <system> tags, and Qwen's chat template rejects the extra
    # mid-conversation system message pydantic-ai would add before retry feedback (HTTP 500).
    settings = ModelSettings(framing_announcement="never")
    if timeout is not None:  # otherwise the model's own
        settings["timeout"] = timeout
    agent = Agent(model, output_type=output, instructions=system, retries=1, model_settings=settings)
    if check is not None:
        @agent.output_validator
        def _grounded(ctx: RunContext[None], reply: ModelT) -> ModelT:
            if ctx.retry == 0 and (feedback := check(reply)):
                raise ModelRetry(feedback)
            return reply
    try:
        result = agent.run_sync(message)
    except (ModelTimeoutError, ModelRequestTimeout):
        raise ChatFailure(504, f"{label}回應逾時。") from None
    except ModelAPIError:
        raise ChatFailure(502, f"{label}無法連線或服務錯誤。") from None
    except UnexpectedModelBehavior:
        raise ChatFailure(502, f"{label}沒有回傳有效分類。") from None
    response = result.response
    if response.model_name != model.model_name or response.finish_reason not in (None, "stop"):
        raise ChatFailure(502, f"{label}模型或結束狀態不符。")
    return result.output


def schema_json(model: type[BaseModel]) -> str:
    return json.dumps(model.model_json_schema(), ensure_ascii=False, sort_keys=True)


def pi_text(stdout: bytes) -> tuple[str, dict[str, int | None]]:
    """The assistant text of one finished Pi JSON run, after checking provider, model and stop reason."""
    try:
        events = [json.loads(line) for line in stdout.decode("utf-8").splitlines() if line.strip()]
    except ValueError:
        raise ChatFailure(502, "模型沒有回傳有效分類。") from None
    if not events or not all(isinstance(event, dict) for event in events):
        raise ChatFailure(502, "模型沒有回傳有效分類。")
    ends = [event for event in events if event.get("type") == "agent_end"]
    if not ends or events[-1].get("type") != "agent_settled" or events[-1].get("aborted") is not False:
        raise ChatFailure(502, "模型沒有回傳有效分類。")
    messages = ends[-1].get("messages")
    assistants = [m for m in messages if isinstance(m, dict) and m.get("role") == "assistant"] if isinstance(messages, list) else []
    if not assistants:
        raise ChatFailure(502, "模型沒有回傳有效分類。")
    message = assistants[-1]
    if (message.get("provider"), message.get("model"), message.get("stopReason")) != (PI_PROVIDER, MODEL, "stop"):
        raise ChatFailure(502, "模型沒有回傳有效分類。")
    content = message.get("content")
    texts = [part.get("text") for part in content
             if isinstance(part, dict) and part.get("type") == "text"] if isinstance(content, list) else []
    if len(texts) != 1 or not isinstance(texts[0], str):
        raise ChatFailure(502, "模型沒有回傳有效分類。")
    usage = message.get("usage") if isinstance(message.get("usage"), dict) else {}
    tokens = {key: usage[key] if type(usage.get(key)) is int else None for key in ("input", "output")}
    return texts[0], tokens


def run_pi(system: str, message: str) -> tuple[str, dict[str, int | None]]:
    env = {key: value for key, value in os.environ.items() if key not in PI_SECRET_ENV}
    argv = ["pi", "-p", "--mode", "json", "--no-session", "--no-tools", "--no-extensions", "--no-mcp",
            "--no-skills", "--no-prompt-templates", "--no-context-files", "--no-approve",
            "--provider", PI_PROVIDER, "--model", MODEL, "--thinking", "off",
            "--system-prompt", system, message]
    with tempfile.TemporaryDirectory() as cwd:
        try:
            completed = subprocess.run(
                argv, cwd=cwd, env=env, shell=False, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, timeout=PI_TIMEOUT_SECONDS, check=False,
            )
        except subprocess.TimeoutExpired:
            raise ChatFailure(504, "模型回應逾時。") from None
        except FileNotFoundError:
            raise ChatFailure(503, "找不到 Pi 執行檔。") from None
        except OSError:
            raise ChatFailure(502, "模型服務未能完成分類。") from None
    if completed.returncode != 0:
        raise ChatFailure(502, "模型服務未能完成分類。")
    return pi_text(completed.stdout)


class PiModel(Model):
    """Luna through the Pi CLI, which holds the OAuth login. Pi takes one system prompt and one message."""

    @property
    def model_name(self) -> str:
        return MODEL

    @property
    def system(self) -> str:
        return PI_PROVIDER

    async def request(self, messages, model_settings, model_request_parameters) -> ModelResponse:
        # A retry arrives as more turns; Pi has no history, so they are flattened into the one message.
        texts = [part.content if isinstance(part, UserPromptPart) else f"上一次回覆：{part.content}"
                 for message in messages for part in message.parts if isinstance(part, (UserPromptPart, TextPart))]
        text, tokens = run_pi(messages[-1].instructions or "", "\n\n".join(texts))
        logger.info("pi request input_tokens=%s output_tokens=%s", tokens["input"], tokens["output"])
        return ModelResponse(parts=[TextPart(text)], model_name=MODEL,
                             usage=RequestUsage(input_tokens=tokens["input"] or 0, output_tokens=tokens["output"] or 0))


PI = PiModel()


def pi_classify(system: str, message: str, model: type[ModelT]) -> ModelT:
    started = time.monotonic()
    try:
        result = classify(PI, system, message, model)
    except ChatFailure as error:
        logger.warning("pi classify status=%d elapsed_ms=%d", error.status,
                       round((time.monotonic() - started) * 1000))
        raise
    logger.info("pi classify status=ok elapsed_ms=%d", round((time.monotonic() - started) * 1000))
    return result
