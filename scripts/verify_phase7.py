#!/usr/bin/env python3
"""Phase 7 verification — updated_at in API and reconciliation logging."""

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
    agent.chat.return_value = ChatResult(text="Try chicken teriyaki!", memories_used=[])
    agent.memory.get_all.return_value = [
        {
            "memory": "User eats chicken",
            "id": "m1",
            "created_at": "2026-06-01T10:00:00Z",
            "updated_at": "2026-06-07T14:30:00Z",
        },
        {
            "memory": "Saving for a trip to Japan",
            "id": "m2",
            "created_at": "2026-06-01T10:00:00Z",
            "updated_at": "2026-06-01T10:00:00Z",
        },
    ]

    with TestClient(create_app(agent=agent)) as client:
        response = client.get("/api/memories", params={"user_id": "priya"})
        assert response.status_code == 200
        data = response.json()
        assert len(data["memories"]) == 2
        diet = data["memories"][0]
        assert diet["updated_at"] == "2026-06-07T14:30:00Z"
        assert diet["created_at"] == "2026-06-01T10:00:00Z"

    print("✓ Phase 7: updated_at exposed via GET /api/memories")
    return 0


if __name__ == "__main__":
    sys.exit(main())
