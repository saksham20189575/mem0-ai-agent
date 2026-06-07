#!/usr/bin/env python3
"""Validate mem0 + Groq LLM + HuggingFace embeddings."""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def main() -> int:
    if not (ROOT / ".env").exists():
        print("✗ Missing .env — copy .env.example to .env and set GROQ_API_KEY")
        return 1

    import os

    if not os.getenv("GROQ_API_KEY"):
        print("✗ GROQ_API_KEY is not set in .env")
        return 1

    sys.path.insert(0, str(ROOT / "src"))
    from memorymate.memory import MemoryClient

    user_id = "smoke_test"
    memory = MemoryClient(config_path=str(ROOT / "config" / "mem0_config.yaml"))
    memory.add(
        [{"role": "user", "content": "My name is Test User."}],
        user_id=user_id,
    )
    results = memory.search("What is my name?", user_id=user_id)
    if not results:
        print("✗ Smoke test failed: no memories returned from search")
        return 1

    qdrant_path = ROOT / "data" / "qdrant"
    if not qdrant_path.exists():
        print(f"✗ Expected Qdrant data directory at {qdrant_path}")
        return 1

    top = results[0]
    print(f"✓ mem0 + Groq LLM + HuggingFace embeddings working")
    print(f"  Retrieved: {top.get('memory', top)}")
    print(f"  Qdrant path: {qdrant_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
