#!/usr/bin/env python3
"""Phase 5 verification — API chat endpoint via TestClient."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from memorymate.agent import ChatResult  # noqa: E402
from memorymate.api import create_app  # noqa: E402


def main() -> int:
    agent = MagicMock()
    agent.chat.return_value = ChatResult(
        text="Got it, Priya!",
        memories_used=[{"memory": "Name is Priya", "score": 0.88}],
    )
    agent.memory.get_all.return_value = [{"memory": "Name is Priya"}]

    with TestClient(create_app(agent=agent)) as client:
        health = client.get("/api/health")
        assert health.status_code == 200

        page = client.get("/")
        assert page.status_code == 200 and "MemoryMate" in page.text

        chat = client.post(
            "/api/chat",
            json={
                "message": "Hi, I'm Priya. I'm vegetarian and saving for Japan.",
                "user_id": "priya",
            },
        )
        assert chat.status_code == 200
        assert chat.json()["response"]

        memories = client.get("/api/memories", params={"user_id": "priya"})
        assert memories.status_code == 200

    print("✓ Phase 5 API routes and static UI entry point working")
    return 0


if __name__ == "__main__":
    sys.exit(main())
