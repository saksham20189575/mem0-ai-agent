"""MemoryMate — stateful personal assistant with long-term memory."""

from memorymate.agent import ChatResult, MemoryMateAgent, create_agent
from memorymate.llm import GroqLLMClient, LLMResponse
from memorymate.memory import MemoryClient
from memorymate.prompts import build_system_prompt

__version__ = "0.1.0"
__all__ = [
    "__version__",
    "MemoryClient",
    "GroqLLMClient",
    "LLMResponse",
    "MemoryMateAgent",
    "ChatResult",
    "create_agent",
    "build_system_prompt",
]
