"""Groq LLM client and prompt tests."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from memorymate.llm import GroqLLMClient, LLMResponse, _parse_tool_calls
from memorymate.prompts import build_system_prompt


def test_build_system_prompt_injects_memories():
    prompt = build_system_prompt("- Name is Priya")
    assert "Name is Priya" in prompt
    assert "MemoryMate" in prompt


def test_build_system_prompt_empty_memories():
    prompt = build_system_prompt("   ")
    assert "- No memories stored yet." in prompt


def test_parse_tool_calls():
    message = SimpleNamespace(
        tool_calls=[
            SimpleNamespace(
                id="call_1",
                function=SimpleNamespace(
                    name="calculate",
                    arguments='{"expression": "2 + 2"}',
                ),
            )
        ]
    )
    parsed = _parse_tool_calls(message)
    assert parsed == [
        {"id": "call_1", "name": "calculate", "arguments": {"expression": "2 + 2"}}
    ]


def test_parse_tool_calls_none():
    message = SimpleNamespace(tool_calls=None)
    assert _parse_tool_calls(message) is None


def test_groq_client_requires_api_key():
    with patch("memorymate.llm.load_dotenv"), patch.dict("os.environ", {}, clear=True):
        with pytest.raises(ValueError, match="GROQ_API_KEY"):
            GroqLLMClient(api_key=None)


def test_groq_client_chat():
    mock_message = SimpleNamespace(content="Hello Priya", tool_calls=None)
    mock_choice = SimpleNamespace(message=mock_message)
    mock_response = SimpleNamespace(choices=[mock_choice])

    with patch("memorymate.llm.Groq") as mock_groq_cls:
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_groq_cls.return_value = mock_client

        client = GroqLLMClient(api_key="test-key")
        result = client.chat(
            [
                {"role": "system", "content": "You know the user is Priya."},
                {"role": "user", "content": "What's my name?"},
            ]
        )

    assert isinstance(result, LLMResponse)
    assert result.text == "Hello Priya"
    assert result.tool_calls is None
    mock_client.chat.completions.create.assert_called_once()
    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["model"] == "llama-3.1-8b-instant"
    assert call_kwargs["max_tokens"] == 512
