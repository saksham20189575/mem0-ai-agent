"""API tests."""

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from memorymate.agent import ChatResult
from memorymate.api import create_app


@pytest.fixture
def mock_agent():
    agent = MagicMock()
    agent.chat.return_value = ChatResult(
        text="Hello Priya!",
        memories_used=[{"memory": "Name is Priya", "score": 0.91, "id": "m1"}],
    )
    agent.memory.get_all.return_value = [
        {
            "memory": "Name is Priya",
            "id": "m1",
            "updated_at": "2026-06-01T10:00:00Z",
        },
        {
            "memory": "User is vegetarian",
            "id": "m2",
            "updated_at": "2026-06-07T14:30:00Z",
        },
    ]
    return agent


@pytest.fixture
def client(mock_agent):
    with TestClient(create_app(agent=mock_agent)) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_config(client):
    response = client.get("/api/config")
    assert response.status_code == 200
    assert "default_user_id" in response.json()


def test_chat(client, mock_agent):
    response = client.post(
        "/api/chat",
        json={"message": "What's my name?", "user_id": "priya"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["response"] == "Hello Priya!"
    assert len(data["memories_used"]) == 1
    assert data["memories_used"][0]["memory"] == "Name is Priya"
    assert data["memories_used"][0]["score"] == 0.91
    mock_agent.chat.assert_called_once_with("What's my name?", user_id="priya")


def test_chat_rejects_empty_message(client):
    response = client.post("/api/chat", json={"message": "", "user_id": "priya"})
    assert response.status_code == 422


def test_list_memories(client, mock_agent):
    response = client.get("/api/memories", params={"user_id": "priya"})
    assert response.status_code == 200
    data = response.json()
    assert data["user_id"] == "priya"
    assert len(data["memories"]) == 2
    assert data["memories"][1]["updated_at"] == "2026-06-07T14:30:00Z"
    mock_agent.memory.get_all.assert_called_once_with(user_id="priya")


def test_root_serves_index(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "MemoryMate" in response.text
