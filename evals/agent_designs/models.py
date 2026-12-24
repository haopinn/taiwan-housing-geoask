"""The models under comparison: two served on this machine by llama.cpp, two by Google's OpenAI-compatible endpoint."""
from __future__ import annotations

from pathlib import Path

from dotenv import dotenv_values
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.profiles import merge_profile
from pydantic_ai.profiles.openai import OpenAIModelProfile
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
from pydantic_ai.settings import ModelSettings

from app import llm

GEMMA_URL = "http://127.0.0.1:8036/v1"
GOOGLE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
MODELS = ("qwen", "gemma", "gemini-4-hydrogen", "gemini-3.5-flash-lite")


def main_checkout() -> Path:
    """`.env` lives in the main checkout only; a worktree's .git file points there."""
    root = Path(__file__).resolve().parents[2]
    git = root / ".git"
    return Path(git.read_text(encoding="utf-8").split(":", 1)[1].strip()).parents[2] if git.is_file() else root


def load(name: str) -> Model:
    if name == "qwen":
        return llm.qwen_model()
    if name == "gemma":
        provider = OpenAICompatibleProvider("llama-server", base_url=GEMMA_URL)
        profile = merge_profile(provider.model_profile("gemma4"), OpenAIModelProfile(openai_chat_supports_max_completion_tokens=False))
        return OpenAIChatModel("gemma4", provider=provider, profile=profile, settings=llm.QWEN_SETTINGS)
    key = dotenv_values(main_checkout() / ".env", interpolate=False).get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("ERROR: GEMINI_API_KEY is not in the main checkout's .env")
    provider = OpenAICompatibleProvider("google", base_url=GOOGLE_URL, api_key=key)
    return OpenAIChatModel(name, provider=provider, settings=ModelSettings(
        temperature=0.2, max_tokens=2048, timeout=45, max_retries=0, extra_body={"reasoning_effort": "low"}))
