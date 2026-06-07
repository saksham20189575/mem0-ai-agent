"""mem0 MemoryClient unit tests (no live API for format/normalize)."""

from unittest.mock import MagicMock, patch

import pytest

from memorymate.memory import (
    MemoryClient,
    SEARCH_TOP_K,
    _fallback_fact_text,
    _looks_like_diet_change,
    _looks_like_fact_update,
    _normalize_user_id,
    _parse_facts_json,
    _should_attempt_reconciliation,
)


def test_format_for_prompt_bullets():
    memories = [
        {"memory": "Name is Priya", "score": 0.9},
        {"memory": "User is vegetarian", "score": 0.8},
        {"memory": "Saving for a trip to Japan", "score": 0.7},
    ]
    text = MemoryClient.format_for_prompt(memories)
    assert text == (
        "- Name is Priya\n"
        "- User is vegetarian\n"
        "- Saving for a trip to Japan"
    )


def test_format_for_prompt_empty():
    assert MemoryClient.format_for_prompt([]) == "- No memories stored yet."


def test_normalize_user_id():
    assert _normalize_user_id("  Priya  ") == "priya"


def test_normalize_user_id_rejects_empty():
    with pytest.raises(ValueError):
        _normalize_user_id("   ")


def test_search_top_k_default():
    assert SEARCH_TOP_K == 3


def test_looks_like_fact_update():
    assert _looks_like_fact_update("Actually I started eating chicken.")
    assert not _looks_like_fact_update("What should I pack for my vacation?")


def test_reconcile_superseded_updates_old_and_deletes_duplicate():
    mem0 = MagicMock()
    client = MemoryClient.__new__(MemoryClient)
    client._memory = mem0

    client.get_all = MagicMock(
        return_value=[
            {"id": "old-diet", "memory": "User is vegetarian", "created_at": "2026-06-01T10:00:00Z"},
        ]
    )
    client.search = MagicMock(
        return_value=[
            {"id": "old-diet", "memory": "User is vegetarian", "score": 0.82},
        ]
    )

    client._reconcile_superseded(
        "priya",
        "Actually I started eating chicken.",
        [{"id": "new-diet", "memory": "User eats chicken", "event": "ADD"}],
    )

    mem0.update.assert_called_once_with("old-diet", "User eats chicken")
    mem0.delete.assert_called_once_with("new-diet")


def test_reconcile_topic_sweep_deletes_multiple_diet_memories():
    mem0 = MagicMock()
    client = MemoryClient.__new__(MemoryClient)
    client._memory = mem0

    client.get_all = MagicMock(
        return_value=[
            {"id": "vegan", "memory": "User is vegan", "created_at": "2026-06-01T10:00:00Z"},
            {"id": "veg", "memory": "User is vegetarian", "created_at": "2026-06-02T10:00:00Z"},
            {"id": "japan", "memory": "Saving for a trip to Japan", "created_at": "2026-06-01T10:00:00Z"},
        ]
    )
    client.search = MagicMock(
        return_value=[
            {"id": "vegan", "memory": "User is vegan", "score": 0.61},
            {"id": "veg", "memory": "User is vegetarian", "score": 0.58},
        ]
    )

    client._reconcile_superseded(
        "priya",
        "Actually I started eating chicken.",
        [{"id": "new-diet", "memory": "User eats chicken", "event": "ADD"}],
    )

    mem0.update.assert_called_once_with("vegan", "User eats chicken")
    mem0.delete.assert_any_call("new-diet")
    mem0.delete.assert_any_call("veg")
    assert mem0.delete.call_count == 2


def test_fallback_fact_text_for_chicken():
    assert _fallback_fact_text("Actually I started eating chicken.", {"diet"}) == "User eats chicken"


def test_diet_change_detection():
    assert _looks_like_diet_change("Update my diet with chicken")
    assert _should_attempt_reconciliation("Update my diet with chicken")
    assert not _looks_like_diet_change("What kind of diet I like?")


def test_search_boosts_latest_diet_memory():
    mem0 = MagicMock()
    client = MemoryClient.__new__(MemoryClient)
    client._memory = mem0
    mem0.search.return_value = {"results": []}
    client.get_all = MagicMock(
        return_value=[
            {
                "id": "diet",
                "memory": "User eats chicken",
                "updated_at": "2026-06-07T14:00:00+00:00",
            },
            {
                "id": "name",
                "memory": "User's name is Priya",
                "updated_at": "2026-06-07T12:00:00+00:00",
            },
        ]
    )

    results = client.search("What kind of diet I like?", user_id="priya")

    assert results[0]["memory"] == "User eats chicken"
    assert results[0]["score"] >= 0.85


def test_parse_facts_json():
    assert _parse_facts_json('{"facts": ["User name is Priya"]}') == ["User name is Priya"]


def test_lightweight_extract_stores_facts_without_mem0_infer():
    mem0 = MagicMock()
    mem0.add.return_value = {"results": [{"id": "m1", "memory": "User name is Priya", "event": "ADD"}]}
    client = MemoryClient.__new__(MemoryClient)
    client._memory = mem0
    client._reconcile_superseded = MagicMock()
    client._get_extract_llm = MagicMock()
    client._get_extract_llm.return_value.chat.return_value = MagicMock(
        text='{"facts": ["User name is Priya"]}'
    )

    with patch("memorymate.memory._use_mem0_infer", return_value=False):
        result = client.add(
            [{"role": "user", "content": "Hi, I'm Priya from India."}],
            user_id="priya",
        )

    assert result["results"]
    mem0.add.assert_called_once()
    assert mem0.add.call_args.kwargs.get("infer") is False


def test_local_memory_update_skips_mem0_llm():
    mem0 = MagicMock()
    client = MemoryClient.__new__(MemoryClient)
    client._memory = mem0
    client.get_all = MagicMock(
        return_value=[
            {"id": "vegan", "memory": "User is vegan", "created_at": "2026-06-01T10:00:00Z"},
        ]
    )
    client._raw_search = MagicMock(return_value=[])
    client._reconcile_topic_conflicts = MagicMock(return_value=True)

    result = client.add(
        [{"role": "user", "content": "Update my diet with chicken"}],
        user_id="priya",
    )

    assert result["results"][0]["event"] == "UPDATE"
    mem0.add.assert_not_called()


def test_reconcile_without_add_event_updates_diet_memory():
    mem0 = MagicMock()
    client = MemoryClient.__new__(MemoryClient)
    client._memory = mem0

    client.get_all = MagicMock(
        return_value=[
            {"id": "vegan", "memory": "User is vegan", "created_at": "2026-06-01T10:00:00Z"},
        ]
    )
    client.search = MagicMock(return_value=[])

    client._reconcile_without_add_event("priya", "Update my diet with chicken")

    mem0.update.assert_called_once_with("vegan", "User eats chicken")
    mem0.delete.assert_not_called()


def test_reconcile_skips_unrelated_memories():
    mem0 = MagicMock()
    client = MemoryClient.__new__(MemoryClient)
    client._memory = mem0

    client.get_all = MagicMock(
        return_value=[
            {"id": "japan", "memory": "Saving for a trip to Japan", "created_at": "2026-06-01T10:00:00Z"},
        ]
    )
    client.search = MagicMock(
        return_value=[
            {"id": "japan", "memory": "Saving for a trip to Japan", "score": 0.31},
        ]
    )

    client._reconcile_superseded(
        "priya",
        "Actually I started eating chicken.",
        [{"id": "new-diet", "memory": "User eats chicken", "event": "ADD"}],
    )

    mem0.update.assert_not_called()
    mem0.delete.assert_not_called()
