#!/usr/bin/env python3
"""Phase 8 verification — semantic scores in chat response and SEARCH_TOP_K."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from memorymate.agent import ChatResult  # noqa: E402
from memorymate.api import create_app  # noqa: E402
from memorymate.memory import SEARCH_TOP_K  # noqa: E402


def main() -> int:
    assert SEARCH_TOP_K == 3

    agent = MagicMock()
    agent.chat.return_value = ChatResult(
        text="Pack light layers and a universal adapter for Japan!",
        memories_used=[
            {
                "memory": "Saving for a trip to Japan",
                "score": 0.78,
                "id": "m1",
            },
        ],
    )

    with TestClient(create_app(agent=agent)) as client:
        response = client.post(
            "/api/chat",
            json={
                "message": "What should I pack for my vacation?",
                "user_id": "priya",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["memories_used"]) == 1
        assert data["memories_used"][0]["score"] == 0.78
        assert "Japan" in data["memories_used"][0]["memory"]

    print("✓ Phase 8: semantic scores exposed in chat memories_used (top_k=3)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
