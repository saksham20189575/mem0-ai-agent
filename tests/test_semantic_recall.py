"""Phase 8 semantic recall demo prompt checks."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from demo_session3 import SEMANTIC_DEMO_PROMPTS, _check_prompt  # noqa: E402


def test_vacation_query_retrieves_japan_without_keyword():
    memories = [
        {"memory": "Saving for a trip to Japan", "score": 0.78},
        {"memory": "User's name is Priya", "score": 0.42},
    ]
    result = _check_prompt(
        memories,
        "What should I pack for my vacation?",
        forbidden_in_query=("japan", "trip"),
        expected_in_memory=("japan",),
        min_score=0.45,
    )
    assert result.passed
    assert result.top_score == 0.78


def test_query_rejects_forbidden_keyword_in_prompt():
    result = _check_prompt(
        [],
        "What should I pack for my Japan vacation?",
        forbidden_in_query=("japan",),
        expected_in_memory=("japan",),
        min_score=0.5,
    )
    assert not result.passed


def test_demo_prompts_avoid_explicit_keywords():
    for spec in SEMANTIC_DEMO_PROMPTS:
        query = str(spec["query"]).lower()
        for word in spec["forbidden_in_query"]:  # type: ignore[union-attr]
            assert word not in query
