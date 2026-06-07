"""MemoryMateAgent loop tests."""

from unittest.mock import MagicMock

from memorymate.agent import MemoryMateAgent, create_agent
from memorymate.llm import LLMResponse


def test_chat_read_augment_write_loop():
    memory = MagicMock()
    memory.search.return_value = [{"memory": "Name is Priya", "score": 0.9}]
    memory.format_for_prompt.return_value = "- Name is Priya"

    llm = MagicMock()
    llm.chat.return_value = LLMResponse(text="Hello Priya!")

    agent = MemoryMateAgent(memory=memory, llm=llm)
    result = agent.chat("What's my name?", user_id="priya")

    memory.search.assert_called_once_with("What's my name?", user_id="priya")
    llm.chat.assert_called_once()
    messages = llm.chat.call_args.args[0]
    assert messages[0]["role"] == "system"
    assert "Name is Priya" in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": "What's my name?"}

    memory.add.assert_called_once()
    add_messages, = memory.add.call_args.args
    assert add_messages == [{"role": "user", "content": "What's my name?"}]
    assert memory.add.call_args.kwargs["user_id"] == "priya"

    assert result.text == "Hello Priya!"
    assert result.memories_used == [{"memory": "Name is Priya", "score": 0.9}]


def test_chat_rejects_empty_message():
    agent = MemoryMateAgent(memory=MagicMock(), llm=MagicMock())
    try:
        agent.chat("   ", user_id="priya")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_create_agent_factory(monkeypatch):
    memory_mock = MagicMock()
    llm_mock = MagicMock()
    monkeypatch.setattr("memorymate.agent.MemoryClient", lambda **_: memory_mock)
    monkeypatch.setattr("memorymate.agent.GroqLLMClient", lambda **_: llm_mock)

    agent = create_agent()
    assert agent.memory is memory_mock
    assert agent.llm is llm_mock
