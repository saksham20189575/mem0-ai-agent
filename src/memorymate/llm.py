"""Groq chat completions client."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from groq import Groq

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHAT_MODEL = "llama-3.1-8b-instant"
DEFAULT_CHAT_MAX_TOKENS = 1024
DEFAULT_TEMPERATURE = 0.7


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[dict[str, Any]] | None = None


def _parse_tool_calls(message: Any) -> list[dict[str, Any]] | None:
    tool_calls = getattr(message, "tool_calls", None)
    if not tool_calls:
        return None

    parsed: list[dict[str, Any]] = []
    for call in tool_calls:
        function = call.function
        raw_args = function.arguments
        if isinstance(raw_args, str):
            arguments = json.loads(raw_args) if raw_args else {}
        elif isinstance(raw_args, dict):
            arguments = raw_args
        else:
            arguments = {}

        parsed.append(
            {
                "id": call.id,
                "name": function.name,
                "arguments": arguments,
            }
        )
    return parsed


class GroqLLMClient:
    """Groq-backed LLM for chat and tool calling."""

    def __init__(
        self,
        model: str | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        api_key: str | None = None,
        max_tokens: int | None = None,
    ):
        load_dotenv(PROJECT_ROOT / ".env")
        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise ValueError("GROQ_API_KEY is not set")

        self.model = model or os.getenv("GROQ_CHAT_MODEL", DEFAULT_CHAT_MODEL)
        self.temperature = temperature
        self.max_tokens = max_tokens or int(
            os.getenv("GROQ_CHAT_MAX_TOKENS", str(DEFAULT_CHAT_MAX_TOKENS))
        )
        self._client = Groq(api_key=key)

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        response = self._client.chat.completions.create(**kwargs)
        message = response.choices[0].message
        tool_calls = _parse_tool_calls(message)
        text = message.content or ""

        logger.info(
            "llm.chat model=%s tool_calls=%d chars=%d",
            self.model,
            len(tool_calls or []),
            len(text),
        )
        return LLMResponse(text=text, tool_calls=tool_calls)
