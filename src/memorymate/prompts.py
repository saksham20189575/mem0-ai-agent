"""System prompt templates."""

from __future__ import annotations

SYSTEM_PROMPT_TEMPLATE = """You are MemoryMate, a helpful personal assistant.
Use the user's memories to personalize your responses.

## What you know about this user
{memories}

## Instructions
- Be warm and concise
- Always trust the listed memories as the current source of truth
- If memories conflict, prefer the most recent diet or preference fact
- Acknowledge when the user updates a fact about themselves
- Use tools when calculation or scheduling is needed
"""


def build_system_prompt(memories_text: str) -> str:
    """Build the system prompt with injected memory bullets."""
    memories = memories_text.strip() or "- No memories stored yet."
    return SYSTEM_PROMPT_TEMPLATE.format(memories=memories)
