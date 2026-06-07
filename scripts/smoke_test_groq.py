#!/usr/bin/env python3
"""Validate Groq chat completions API."""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

MODEL = "llama-3.3-70b-versatile"


def main() -> int:
    if not (ROOT / ".env").exists():
        print("✗ Missing .env — copy .env.example to .env and set GROQ_API_KEY")
        return 1

    import os

    if not os.getenv("GROQ_API_KEY"):
        print("✗ GROQ_API_KEY is not set in .env")
        return 1

    from groq import Groq

    client = Groq()
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Say hello in one word."}],
        max_tokens=10,
    )
    text = (response.choices[0].message.content or "").strip()
    if not text:
        print("✗ Groq returned an empty response")
        return 1

    print(f"✓ Groq chat API working (model={MODEL})")
    print(f"  Response: {text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
