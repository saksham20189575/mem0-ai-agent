#!/usr/bin/env python3
"""Phase 3 verification — Groq client with memory-injected system prompt."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from memorymate.llm import GroqLLMClient  # noqa: E402
from memorymate.prompts import build_system_prompt  # noqa: E402


def main() -> int:
    llm = GroqLLMClient()
    messages = [
        {"role": "system", "content": build_system_prompt("- Name is Priya")},
        {"role": "user", "content": "What's my name?"},
    ]
    response = llm.chat(messages)
    print(response.text)

    if "priya" not in response.text.lower():
        print("✗ Expected response to mention Priya")
        return 1

    print("✓ Groq responded using injected memory context")
    return 0


if __name__ == "__main__":
    sys.exit(main())
