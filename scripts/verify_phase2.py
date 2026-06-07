#!/usr/bin/env python3
"""Phase 2 verification — MemoryClient add, search, format, get_all."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from memorymate.memory import MemoryClient  # noqa: E402


def main() -> int:
    mem = MemoryClient()
    user_id = "priya_phase2"

    mem.add(
        [
            {"role": "user", "content": "I'm Priya, vegetarian, saving for Japan."},
            {"role": "assistant", "content": "Got it!"},
        ],
        user_id=user_id,
    )

    results = mem.search("diet preferences", user_id=user_id)
    print(mem.format_for_prompt(results))

    all_mems = mem.get_all(user_id=user_id)
    print(f"\nStored {len(all_mems)} memories")
    return 0 if all_mems else 1


if __name__ == "__main__":
    sys.exit(main())
