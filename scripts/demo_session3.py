#!/usr/bin/env python3
"""Scripted demo: semantic recall without keyword match (Phase 8).

PREREQUISITE: Priya profile with a Japan trip goal stored (Session 1).
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from memorymate.agent import create_agent  # noqa: E402
from memorymate.memory import SEARCH_TOP_K  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")

# Demo prompts that avoid explicit keywords (see implementation-plan Phase 8).
SEMANTIC_DEMO_PROMPTS: tuple[dict[str, object], ...] = (
    {
        "query": "What should I pack for my vacation?",
        "forbidden_in_query": ("japan", "trip"),
        "expected_in_memory": ("japan",),
        "min_score": 0.45,
    },
    {
        "query": "Any dinner ideas that fit my travel plans?",
        "forbidden_in_query": ("japan", "trip"),
        "expected_in_memory": ("japan", "trip", "saving"),
        "min_score": 0.4,
    },
    {
        "query": "How much should I budget for flights?",
        "forbidden_in_query": ("japan",),
        "expected_in_memory": ("japan", "trip", "saving"),
        "min_score": 0.4,
    },
)


@dataclass
class PromptResult:
    query: str
    passed: bool
    detail: str
    top_memory: str | None = None
    top_score: float | None = None


def _check_prompt(
    memories: list[dict],
    query: str,
    forbidden_in_query: tuple[str, ...],
    expected_in_memory: tuple[str, ...],
    min_score: float,
) -> PromptResult:
    query_lower = query.lower()
    for word in forbidden_in_query:
        if word in query_lower:
            return PromptResult(
                query=query,
                passed=False,
                detail=f"Query should not contain {word!r} (keyword leak)",
            )

    if not memories:
        return PromptResult(
            query=query,
            passed=False,
            detail="No memories retrieved",
        )

    top = memories[0]
    top_text = (top.get("memory") or "").lower()
    top_score = top.get("score")

    if top_score is None:
        return PromptResult(
            query=query,
            passed=False,
            detail="Top result missing score",
            top_memory=top.get("memory"),
        )

    if top_score < min_score:
        return PromptResult(
            query=query,
            passed=False,
            detail=f"Top score {top_score:.2f} below minimum {min_score:.2f}",
            top_memory=top.get("memory"),
            top_score=top_score,
        )

    if not any(term in top_text for term in expected_in_memory):
        combined = " ".join(m.get("memory", "").lower() for m in memories)
        if not any(term in combined for term in expected_in_memory):
            return PromptResult(
                query=query,
                passed=False,
                detail=f"No expected terms {expected_in_memory} in top-{len(memories)} results",
                top_memory=top.get("memory"),
                top_score=top_score,
            )

    return PromptResult(
        query=query,
        passed=True,
        detail="Semantic match without keyword overlap",
        top_memory=top.get("memory"),
        top_score=top_score,
    )


def main() -> int:
    user_id = "priya"
    agent = create_agent(config_path=str(ROOT / "config" / "mem0_config.yaml"))

    stored = agent.memory.get_all(user_id=user_id)
    stored_text = " ".join(m.get("memory", "") for m in stored).lower()
    if "japan" not in stored_text:
        print("✗ Japan trip memory not found — complete Session 1 first")
        print('  Example: "Hi, I\'m Priya. I\'m vegetarian and saving for a trip to Japan."')
        return 1

    print("=== Phase 8 demo: semantic recall ===")
    print(f"Search top_k={SEARCH_TOP_K}\n")

    results: list[PromptResult] = []
    for spec in SEMANTIC_DEMO_PROMPTS:
        query = str(spec["query"])
        print(f'Query: "{query}"')
        memories = agent.memory.search(query, user_id=user_id)
        for idx, mem in enumerate(memories, start=1):
            score = mem.get("score")
            score_text = f"{score:.2f}" if score is not None else "?"
            print(f"  {idx}. [{score_text}] {mem.get('memory')}")

        result = _check_prompt(
            memories,
            query,
            tuple(spec["forbidden_in_query"]),  # type: ignore[arg-type]
            tuple(spec["expected_in_memory"]),  # type: ignore[arg-type]
            float(spec["min_score"]),
        )
        results.append(result)
        status = "✓" if result.passed else "✗"
        print(f"  {status} {result.detail}\n")

    # Live demo turn — full agent loop with primary prompt.
    primary = SEMANTIC_DEMO_PROMPTS[0]
    primary_query = str(primary["query"])
    print(f'--- Live turn: "{primary_query}" ---\n')
    chat = agent.chat(primary_query, user_id=user_id)
    print(f"Agent: {chat.text}\n")
    for mem in chat.memories_used:
        score = mem.get("score")
        score_text = f"{score:.2f}" if score is not None else "?"
        print(f"  Retrieved [{score_text}] {mem.get('memory')}")

    failed = [r for r in results if not r.passed]
    if failed:
        print(f"\n✗ {len(failed)} semantic recall check(s) failed")
        return 1

    response_lower = chat.text.lower()
    if "japan" not in response_lower and "pack" not in response_lower:
        print("\n⚠ Agent response did not clearly reference Japan or packing (Groq may vary)")

    print("\n✓ Semantic recall demo: indirect queries retrieved Japan trip without keywords")
    print('  Narration hook: [mem0] RETRIEVE → "vacation" matched "Japan trip" (score ~0.7+)')
    return 0


if __name__ == "__main__":
    sys.exit(main())
