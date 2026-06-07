#!/usr/bin/env python3
"""Scripted demo: contradiction / reconciliation (Phase 7).

PREREQUISITE: Session 1 complete (Priya, vegetarian, Japan trip).
Seed priya via the UI or run a Session 1 intro turn first.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from memorymate.agent import create_agent  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")

_DIET_KEYWORDS = ("vegetarian", "vegan", "chicken", "meat", "diet", "eat", "eats")


def _diet_memories(stored: list[dict]) -> list[dict]:
    return [
        m
        for m in stored
        if any(k in m.get("memory", "").lower() for k in _DIET_KEYWORDS)
    ]


def _print_memories(label: str, stored: list[dict]) -> None:
    print(f"{label}: {len(stored)} memories")
    for m in stored:
        ts = m.get("updated_at") or m.get("created_at") or "?"
        print(f"  [{m.get('id', '?')}] {m.get('memory')} (updated: {ts})")


def main() -> int:
    user_id = "priya"
    agent = create_agent(config_path=str(ROOT / "config" / "mem0_config.yaml"))

    stored = agent.memory.get_all(user_id=user_id)
    if not stored:
        print("✗ No memories found for priya — complete Session 1 first")
        print("  Example: Hi, I'm Priya. I'm vegetarian and saving for a trip to Japan.")
        return 1

    stored_text = " ".join(m.get("memory", "") for m in stored).lower()
    if "japan" not in stored_text:
        print("✗ Japan trip memory not found — complete Session 1 first")
        return 1

    print("=== Phase 7 demo: self-updating memory ===\n")
    _print_memories("Before", stored)
    print(f"\nDiet-related memories before: {len(_diet_memories(stored))}\n")

    print('User: "Actually I started eating chicken. Suggest a dinner for tonight."\n')
    result = agent.chat(
        "Actually I started eating chicken. Suggest a dinner for tonight.",
        user_id=user_id,
    )
    print(f"Agent: {result.text}\n")

    time.sleep(2)

    stored_after = agent.memory.get_all(user_id=user_id)
    diet_after = _diet_memories(stored_after)
    after_text = " ".join(m.get("memory", "") for m in stored_after).lower()

    print()
    _print_memories("After", stored_after)
    print(f"\nDiet-related memories after: {len(diet_after)}")

    if len(diet_after) > 1:
        print(f"✗ Multiple diet memories ({len(diet_after)}) — reconciliation failed")
        return 1

    if diet_after:
        diet_text = diet_after[0].get("memory", "").lower()
        if "vegetarian" in diet_text:
            print("✗ Diet memory still says vegetarian")
            return 1
        if "chicken" not in diet_text and "meat" not in diet_text:
            print("✗ Diet memory not updated to reflect chicken")
            return 1

    if "vegetarian" in after_text and "chicken" in after_text:
        print("✗ Both vegetarian and chicken facts present — reconciliation failed")
        return 1

    if "japan" not in after_text:
        print("✗ Japan trip memory was lost")
        return 1

    if "vegetarian" in result.text.lower():
        print("✗ Agent still references vegetarian diet in response")
        return 1

    print("\n✓ Reconciliation demo: single diet fact updated, Japan trip preserved")
    print("  Narration hook: [mem0] RECONCILE → UPDATE diet=vegetarian → diet=eats chicken")
    return 0


if __name__ == "__main__":
    sys.exit(main())
