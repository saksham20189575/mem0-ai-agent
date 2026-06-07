"""mem0 client wrapper — search, add, format_for_prompt."""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from mem0 import Memory

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Signals that the user is correcting or replacing a stored fact.
_UPDATE_CUES = (
    "actually",
    "no longer",
    "not anymore",
    "anymore",
    "used to",
    "started eating",
    "stopped eating",
    "started ",
    "stopped ",
    "changed ",
    "switched ",
    "now i ",
    "now i'm",
    "instead of",
    "update my",
    "update ",
    "include ",
)

# Diet change phrasing that should reconcile even without "actually".
_DIET_CHANGE_VERBS = (
    "update",
    "change",
    "switch",
    "include",
    "add",
    "start",
    "eat",
    "eats",
    "chicken",
    "meat",
    "vegetarian",
    "vegan",
)

_RECONCILE_MIN_SCORE = 0.55
_RECONCILE_MIN_SCORE_WITH_CUE = 0.45

# Default retrieval breadth for agent turns (Phase 8).
SEARCH_TOP_K = 3

DEFAULT_MEM0_MODEL = "llama-3.1-8b-instant"
DEFAULT_MEM0_MAX_TOKENS = 512

_LIGHTWEIGHT_EXTRACTION_SYSTEM = """You extract concise user facts for a personal assistant memory store.
Return ONLY valid JSON: {"facts": ["User ..."]}
Rules:
- Maximum 3 facts from the user message
- Third person ("User ..."), one short sentence each
- Only explicitly stated information; no guessing
- Return {"facts": []} if nothing worth storing"""


def _use_mem0_infer() -> bool:
    return os.getenv("MEMORYMATE_USE_MEM0_INFER", "false").lower() in ("1", "true", "yes")


def _parse_facts_json(text: str) -> list[str]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    data = json.loads(cleaned)
    facts = data.get("facts", [])
    return [str(fact).strip() for fact in facts if str(fact).strip()][:3]

# Topic keywords for supersession sweeps (Phase 7 reconciliation).
_DIET_KEYWORDS = (
    "vegetarian",
    "vegan",
    "meat",
    "chicken",
    "beef",
    "pork",
    "fish",
    "seafood",
    "diet",
    "eating",
    "eats",
    "eat",
    "food",
    "dinner",
    "lunch",
    "breakfast",
    "omnivore",
    "pescatarian",
    "halal",
    "kosher",
)


def _detect_topics(text: str) -> set[str]:
    lowered = text.lower()
    topics: set[str] = set()
    if any(keyword in lowered for keyword in _DIET_KEYWORDS):
        topics.add("diet")
    return topics


def _fallback_fact_text(user_message: str, topics: set[str]) -> str | None:
    """Best-effort fact when mem0 extraction is unavailable."""
    lowered = user_message.lower()
    if "diet" not in topics:
        return None
    if "chicken" in lowered:
        return "User eats chicken"
    if "vegan" in lowered and any(
        cue in lowered for cue in ("no longer", "not anymore", "stopped", "quit")
    ):
        return "User is no longer vegan"
    if "vegetarian" in lowered and any(
        cue in lowered for cue in ("no longer", "not anymore", "stopped", "quit")
    ):
        return "User is no longer vegetarian"
    if "meat" in lowered:
        return "User eats meat"
    cleaned = user_message.strip().rstrip(".")
    return f"User updated their diet: {cleaned}"


def _normalize_user_id(user_id: str) -> str:
    normalized = user_id.strip().lower()
    if not normalized:
        raise ValueError("user_id must be a non-empty string")
    return normalized


def _resolve_config_path(config_path: str | Path) -> Path:
    path = Path(config_path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _looks_like_fact_update(message: str) -> bool:
    lowered = message.lower()
    return any(cue in lowered for cue in _UPDATE_CUES)


def _looks_like_diet_change(message: str) -> bool:
    if "diet" not in _detect_topics(message):
        return False
    lowered = message.lower()
    return any(verb in lowered for verb in _DIET_CHANGE_VERBS)


def _should_attempt_reconciliation(message: str) -> bool:
    return _looks_like_fact_update(message) or _looks_like_diet_change(message)


def _normalize_memory_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _load_mem0_config(config_path: Path) -> dict[str, Any]:
    with config_path.open() as f:
        config = yaml.safe_load(f)

    qdrant = config.get("vector_store", {}).get("config", {})
    qdrant_path = qdrant.get("path", "./data/qdrant")
    qdrant["path"] = str((PROJECT_ROOT / qdrant_path).resolve())

    llm_config = config.setdefault("llm", {}).setdefault("config", {})
    llm_config["model"] = os.getenv("GROQ_MEM0_MODEL", DEFAULT_MEM0_MODEL)
    llm_config["max_tokens"] = int(
        os.getenv("GROQ_MEM0_MAX_TOKENS", str(DEFAULT_MEM0_MAX_TOKENS))
    )
    return config


class MemoryClient:
    """Thin wrapper around mem0 Memory."""

    def __init__(self, config_path: str = "config/mem0_config.yaml"):
        load_dotenv(PROJECT_ROOT / ".env")
        resolved = _resolve_config_path(config_path)
        if not resolved.exists():
            raise FileNotFoundError(f"mem0 config not found: {resolved}")

        self.config_path = resolved
        self._memory = Memory.from_config(_load_mem0_config(resolved))
        self._extract_llm = None

    def _get_extract_llm(self):
        if self._extract_llm is None:
            from memorymate.llm import GroqLLMClient

            self._extract_llm = GroqLLMClient(
                model=os.getenv("GROQ_MEM0_MODEL", DEFAULT_MEM0_MODEL),
                temperature=0.1,
                max_tokens=int(os.getenv("GROQ_MEM0_MAX_TOKENS", str(DEFAULT_MEM0_MAX_TOKENS))),
            )
        return self._extract_llm

    def search(self, query: str, user_id: str, top_k: int = SEARCH_TOP_K) -> list[dict]:
        user_id = _normalize_user_id(user_id)
        response = self._memory.search(
            query,
            filters={"user_id": user_id},
            top_k=top_k,
        )
        results = response.get("results", [])
        results = self._boost_topic_memories(user_id, query, results, top_k=top_k)
        top_score = results[0].get("score") if results else None
        logger.info(
            "memory.search query=%r user_id=%s count=%d top_score=%s",
            query,
            user_id,
            len(results),
            top_score,
        )
        return results

    def _boost_topic_memories(
        self,
        user_id: str,
        query: str,
        results: list[dict[str, Any]],
        *,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Ensure the latest same-topic memory surfaces for indirect queries."""
        query_topics = _detect_topics(query)
        if not query_topics:
            return results[:top_k]

        all_memories = self.get_all(user_id)
        topic_memories = [
            memory
            for memory in all_memories
            if memory.get("id")
            and memory.get("memory")
            and (query_topics & _detect_topics(str(memory["memory"])))
        ]
        if not topic_memories:
            return results[:top_k]

        topic_memories.sort(
            key=lambda memory: memory.get("updated_at") or memory.get("created_at") or "",
            reverse=True,
        )
        latest = dict(topic_memories[0])
        latest_id = str(latest["id"])
        best_score = max((item.get("score") or 0.0 for item in results), default=0.7)
        latest["score"] = max(best_score, 0.85)

        filtered = [item for item in results if str(item.get("id")) != latest_id]
        merged = [latest, *filtered]
        return merged[:top_k]

    def add(self, messages: list[dict], user_id: str) -> dict[str, Any]:
        user_id = _normalize_user_id(user_id)
        user_message = self._latest_user_message(messages)

        # Skip mem0 LLM extraction for diet updates we handle locally (saves Groq quota).
        if user_message:
            local_result = self._try_local_memory_update(user_id, user_message)
            if local_result is not None:
                return local_result

            if not _use_mem0_infer():
                lightweight = self._try_lightweight_extract_and_store(user_id, user_message)
                if lightweight is not None:
                    return lightweight

        result = self._memory.add(messages, user_id=user_id)
        events = result.get("results", []) if isinstance(result, dict) else []
        for item in events:
            event = item.get("event", "UNKNOWN")
            memory_text = item.get("memory", "")
            preview = memory_text[:80] + "…" if len(memory_text) > 80 else memory_text
            logger.info(
                "memory.add event=%s memory=%r user_id=%s",
                event,
                preview,
                user_id,
            )
        logger.info(
            "memory.add user_id=%s messages=%d events=%d",
            user_id,
            len(messages),
            len(events),
        )
        if not events:
            logger.warning(
                "memory.add produced no memory events for user_id=%s — "
                "extraction may have failed (check Groq rate limits)",
                user_id,
            )
            if user_message:
                self._reconcile_without_add_event(user_id, user_message)
                fallback = self._store_raw_user_message(user_id, user_message)
                if fallback.get("results"):
                    return fallback
        elif user_message and events:
            self._reconcile_superseded(user_id, user_message, events)
        return result if isinstance(result, dict) else {}

    def _try_lightweight_extract_and_store(
        self,
        user_id: str,
        user_message: str,
    ) -> dict[str, Any] | None:
        """Small Groq prompt (~500 tokens) instead of mem0's 9k-token V3 pipeline."""
        try:
            response = self._get_extract_llm().chat(
                [
                    {"role": "system", "content": _LIGHTWEIGHT_EXTRACTION_SYSTEM},
                    {"role": "user", "content": user_message[:2000]},
                ],
                temperature=0.1,
                max_tokens=512,
            )
            facts = _parse_facts_json(response.text)
        except Exception as exc:
            logger.warning("memory.add lightweight extraction failed: %s", exc)
            return self._store_raw_user_message(user_id, user_message)

        if not facts:
            logger.info("memory.add lightweight: no facts extracted user_id=%s", user_id)
            return {"results": []}

        events: list[dict[str, Any]] = []
        for fact in facts:
            stored = self._memory.add(
                [{"role": "user", "content": fact}],
                user_id=user_id,
                infer=False,
            )
            if isinstance(stored, dict):
                events.extend(stored.get("results", []))

        if events:
            self._reconcile_superseded(user_id, user_message, events)

        logger.info(
            "memory.add lightweight user_id=%s facts=%d (skipped mem0 V3 infer)",
            user_id,
            len(events),
        )
        return {"results": events}

    def _store_raw_user_message(
        self,
        user_id: str,
        user_message: str,
    ) -> dict[str, Any]:
        if not user_message.strip():
            return {"results": []}
        text = user_message.strip()[:500]
        result = self._memory.add(
            [{"role": "user", "content": text}],
            user_id=user_id,
            infer=False,
        )
        logger.info("memory.add raw infer=False user_id=%s chars=%d", user_id, len(text))
        return result if isinstance(result, dict) else {"results": []}

    def _raw_search(
        self,
        query: str,
        user_id: str,
        *,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        response = self._memory.search(
            query,
            filters={"user_id": user_id},
            top_k=top_k,
        )
        return response.get("results", [])

    def _try_local_memory_update(
        self,
        user_id: str,
        user_message: str,
    ) -> dict[str, Any] | None:
        """Apply diet/fact updates without calling the mem0 extraction LLM."""
        if not _should_attempt_reconciliation(user_message):
            return None

        topics = _detect_topics(user_message)
        if not topics:
            return None

        new_text = _fallback_fact_text(user_message, topics)
        if not new_text:
            return None

        all_memories = self.get_all(user_id)
        related = self._raw_search(user_message, user_id=user_id, top_k=10)
        search_rank = {
            str(item["id"]): index
            for index, item in enumerate(related)
            if item.get("id")
        }

        if self._reconcile_topic_conflicts(
            user_id,
            new_id="__local__",
            new_text=new_text,
            topics=topics,
            all_memories=all_memories,
            search_rank=search_rank,
        ):
            logger.info(
                "memory.add local reconcile user_id=%s memory=%r (no Groq extraction call)",
                user_id,
                new_text[:80],
            )
            return {"results": [{"memory": new_text, "event": "UPDATE"}]}

        # No existing same-topic memory — store fact directly without LLM extraction.
        result = self._memory.add(
            [{"role": "user", "content": new_text}],
            user_id=user_id,
            infer=False,
        )
        logger.info(
            "memory.add local store infer=False user_id=%s memory=%r",
            user_id,
            new_text[:80],
        )
        return result if isinstance(result, dict) else {"results": []}

    def _reconcile_without_add_event(self, user_id: str, user_message: str) -> None:
        """Update stored facts directly when mem0 extraction returns nothing."""
        if not _should_attempt_reconciliation(user_message):
            return

        topics = _detect_topics(user_message)
        if not topics:
            return

        new_text = _fallback_fact_text(user_message, topics)
        if not new_text:
            return

        all_memories = self.get_all(user_id)
        related = self.search(user_message, user_id=user_id, top_k=10)
        search_rank = {
            str(item["id"]): index
            for index, item in enumerate(related)
            if item.get("id")
        }

        if self._reconcile_topic_conflicts(
            user_id,
            new_id="__fallback__",
            new_text=new_text,
            topics=topics,
            all_memories=all_memories,
            search_rank=search_rank,
        ):
            return

        logger.info(
            "memory.reconcile skipped fallback — no conflicting memories for topics=%s user_id=%s",
            topics,
            user_id,
        )

    @staticmethod
    def _latest_user_message(messages: list[dict]) -> str:
        for message in reversed(messages):
            if message.get("role") == "user":
                content = message.get("content", "")
                if isinstance(content, str) and content.strip():
                    return content.strip()
        return ""

    def _reconcile_superseded(
        self,
        user_id: str,
        user_message: str,
        events: list[dict[str, Any]],
    ) -> None:
        """Update superseded facts after mem0 V3 ADD-only extraction."""
        new_adds = [
            event
            for event in events
            if event.get("event") == "ADD" and event.get("id") and event.get("memory")
        ]
        if not new_adds:
            return

        has_update_cue = _should_attempt_reconciliation(user_message)
        all_memories = self.get_all(user_id)
        related = self.search(user_message, user_id=user_id, top_k=10)
        search_rank = {
            str(item["id"]): index
            for index, item in enumerate(related)
            if item.get("id")
        }
        min_score = _RECONCILE_MIN_SCORE_WITH_CUE if has_update_cue else _RECONCILE_MIN_SCORE

        for new_event in new_adds:
            new_id = str(new_event["id"])
            new_text = str(new_event["memory"])
            if not new_text.strip():
                continue

            topics = _detect_topics(new_text) | _detect_topics(user_message)
            if has_update_cue and topics:
                if self._reconcile_topic_conflicts(
                    user_id,
                    new_id=new_id,
                    new_text=new_text,
                    topics=topics,
                    all_memories=all_memories,
                    search_rank=search_rank,
                ):
                    continue

            candidate = self._find_search_reconcile_candidate(
                related,
                new_id=new_id,
                new_text=new_text,
                min_score=min_score,
            )
            if candidate is None:
                continue

            self._apply_reconciliation(
                user_id=user_id,
                primary_id=str(candidate["id"]),
                primary_text=str(candidate["memory"]),
                new_id=new_id,
                new_text=new_text,
                extra_delete_ids=(),
            )

    @staticmethod
    def _find_search_reconcile_candidate(
        related: list[dict[str, Any]],
        *,
        new_id: str,
        new_text: str,
        min_score: float,
    ) -> dict[str, Any] | None:
        candidate: dict[str, Any] | None = None
        for item in related:
            old_id = item.get("id")
            old_text = item.get("memory")
            score = item.get("score") or 0.0
            if not old_id or not old_text:
                continue
            if str(old_id) == new_id:
                continue
            if _normalize_memory_text(old_text) == _normalize_memory_text(new_text):
                continue
            if score < min_score:
                continue
            if candidate is None or score > (candidate.get("score") or 0.0):
                candidate = item
        return candidate

    def _reconcile_topic_conflicts(
        self,
        user_id: str,
        *,
        new_id: str,
        new_text: str,
        topics: set[str],
        all_memories: list[dict[str, Any]],
        search_rank: dict[str, int],
    ) -> bool:
        """Replace all same-topic memories with one updated fact."""
        conflicts: list[dict[str, Any]] = []
        for memory in all_memories:
            memory_id = memory.get("id")
            memory_text = memory.get("memory")
            if not memory_id or not memory_text:
                continue
            if str(memory_id) == new_id:
                continue
            if not (topics & _detect_topics(memory_text)):
                continue
            if _normalize_memory_text(memory_text) == _normalize_memory_text(new_text):
                continue
            conflicts.append(memory)

        if not conflicts:
            return False

        conflicts.sort(
            key=lambda memory: (
                search_rank.get(str(memory["id"]), 999),
                memory.get("created_at") or "",
            )
        )
        primary = conflicts[0]
        extra_delete_ids = [str(memory["id"]) for memory in conflicts[1:]]
        self._apply_reconciliation(
            user_id=user_id,
            primary_id=str(primary["id"]),
            primary_text=str(primary["memory"]),
            new_id=new_id,
            new_text=new_text,
            extra_delete_ids=extra_delete_ids,
        )
        return True

    def _apply_reconciliation(
        self,
        *,
        user_id: str,
        primary_id: str,
        primary_text: str,
        new_id: str,
        new_text: str,
        extra_delete_ids: tuple[str, ...] | list[str],
    ) -> None:
        ids_to_delete = {memory_id for memory_id in extra_delete_ids if memory_id}
        if new_id not in ("__fallback__", "__local__") and new_id != primary_id:
            ids_to_delete.add(new_id)

        try:
            self._memory.update(primary_id, new_text)
            logger.info(
                "memory.reconcile event=UPDATE old_id=%s old=%r new=%r user_id=%s",
                primary_id,
                primary_text[:80],
                new_text[:80],
                user_id,
            )
            for memory_id in ids_to_delete:
                self._memory.delete(memory_id)
                logger.info(
                    "memory.reconcile event=DELETE duplicate_id=%s user_id=%s",
                    memory_id,
                    user_id,
                )
        except Exception as exc:
            logger.warning(
                "memory.reconcile failed primary_id=%s new_id=%s user_id=%s: %s",
                primary_id,
                new_id,
                user_id,
                exc,
            )

    def get_all(self, user_id: str) -> list[dict]:
        user_id = _normalize_user_id(user_id)
        response = self._memory.get_all(filters={"user_id": user_id})
        results = response.get("results", [])
        logger.info("memory.get_all user_id=%s count=%d", user_id, len(results))
        return results

    @staticmethod
    def format_for_prompt(memories: list[dict]) -> str:
        if not memories:
            return "- No memories stored yet."

        lines: list[str] = []
        for item in memories:
            text = item.get("memory") if isinstance(item, dict) else str(item)
            if text:
                lines.append(f"- {text}")
        return "\n".join(lines) if lines else "- No memories stored yet."
