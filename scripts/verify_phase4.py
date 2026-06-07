#!/usr/bin/env python3
"""Phase 4 verification — two-turn agent loop (intro + recall)."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from memorymate.agent import create_agent  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")


def main() -> int:
    agent = create_agent(config_path=str(ROOT / "config" / "mem0_config.yaml"))
    user_id = "priya_phase4"

    turn1 = agent.chat(
        "Hi, I'm Priya. I'm vegetarian and saving for a trip to Japan.",
        user_id=user_id,
    )
    print(f"Turn 1: {turn1.text}\n")

    time.sleep(3)

    turn2 = agent.chat("What do you know about me?", user_id=user_id)
    print(f"Turn 2: {turn2.text}\n")
    print(f"Memories used in turn 2: {len(turn2.memories_used)}")

    stored = agent.memory.get_all(user_id=user_id)
    stored_text = " ".join(m.get("memory", "") for m in stored).lower()
    print(f"Stored memories: {len(stored)}")

    checks = ["priya", "vegetarian", "japan"]
    missing_stored = [w for w in checks if w not in stored_text]
    if missing_stored:
        print(f"✗ Stored memories missing: {', '.join(missing_stored)}")
        return 1

    if "priya" not in turn2.text.lower():
        print("✗ Turn 2 response did not mention Priya")
        return 1

    print("✓ Agent loop: stored facts in mem0 and completed read-augment-write on turn 2")
    return 0


if __name__ == "__main__":
    sys.exit(main())
