"""Core agent loop — search → prompt → Groq → add."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from memorymate.llm import GroqLLMClient, LLMResponse
from memorymate.memory import MemoryClient
from memorymate.prompts import build_system_prompt

logger = logging.getLogger(__name__)


@dataclass
class ChatResult:
    text: str
    memories_used: list[dict]


class MemoryMateAgent:
    """Orchestrates mem0 and Groq for each chat turn."""

    def __init__(
        self,
        memory: MemoryClient,
        llm: GroqLLMClient,
        tools: list | None = None,
    ):
        self.memory = memory
        self.llm = llm
        self.tools = tools or []

    def chat(self, user_message: str, user_id: str) -> ChatResult:
        user_message = user_message.strip()
        if not user_message:
            raise ValueError("user_message must not be empty")

        memories = self.memory.search(user_message, user_id=user_id)
        logger.info("[agent] search → %d memories", len(memories))

        system = build_system_prompt(self.memory.format_for_prompt(memories))
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_message},
        ]

        # Tool execution loop — Phase 9
        tools = self.tools if self.tools else None
        response = self.llm.chat(messages, tools=tools)
        response = self._finalize_response(messages, response, tools)
        logger.info("[agent] groq → response (%d chars)", len(response.text))

        # User message only — avoids re-extracting stale facts from assistant echoes.
        self.memory.add(
            [{"role": "user", "content": user_message}],
            user_id=user_id,
        )
        logger.info("[agent] add → stored")

        return ChatResult(text=response.text, memories_used=memories)

    def _finalize_response(
        self,
        messages: list[dict],
        response: LLMResponse,
        tools: list | None,
    ) -> LLMResponse:
        """Run tool loop when tools are enabled (Phase 9)."""
        if not response.tool_calls or not tools:
            if response.tool_calls and not tools:
                logger.warning("[agent] groq returned tool_calls but no tools are registered")
            return response

        raise NotImplementedError("Tool execution loop — Phase 9")


def create_agent(
    config_path: str = "config/mem0_config.yaml",
    model: str | None = None,
) -> MemoryMateAgent:
    """Build a ready-to-use agent with default memory and Groq clients."""
    llm_kwargs = {} if model is None else {"model": model}
    return MemoryMateAgent(
        memory=MemoryClient(config_path=config_path),
        llm=GroqLLMClient(**llm_kwargs),
    )
