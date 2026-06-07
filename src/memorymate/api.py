"""FastAPI app and /api/chat routes."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from memorymate.agent import MemoryMateAgent, create_agent

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = PROJECT_ROOT / "static"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    user_id: str = Field(min_length=1, max_length=128)


class MemoryItem(BaseModel):
    memory: str
    score: float | None = None
    id: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class ChatResponse(BaseModel):
    response: str
    memories_used: list[MemoryItem]


class MemoriesResponse(BaseModel):
    user_id: str
    memories: list[MemoryItem]


class ConfigResponse(BaseModel):
    default_user_id: str


def _to_memory_items(items: list[dict[str, Any]]) -> list[MemoryItem]:
    result: list[MemoryItem] = []
    for item in items:
        memory = item.get("memory")
        if not memory:
            continue
        result.append(
            MemoryItem(
                memory=memory,
                score=item.get("score"),
                id=item.get("id"),
                created_at=item.get("created_at"),
                updated_at=item.get("updated_at"),
            )
        )
    return result


def create_app(agent: MemoryMateAgent | None = None) -> FastAPI:
    load_dotenv(PROJECT_ROOT / ".env")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("Starting MemoryMate agent")
        app.state.agent = agent or create_agent(
            config_path=str(PROJECT_ROOT / "config" / "mem0_config.yaml")
        )
        yield
        logger.info("Shutting down MemoryMate agent")

    application = FastAPI(
        title="MemoryMate",
        version="0.1.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost",
            "http://localhost:8000",
            "http://127.0.0.1",
            "http://127.0.0.1:8000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if STATIC_DIR.is_dir():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/")
    async def root():
        index = STATIC_DIR / "index.html"
        if not index.exists():
            raise HTTPException(status_code=404, detail="UI not found")
        return FileResponse(index)

    @application.get("/api/health")
    async def health():
        return {"status": "ok"}

    @application.get("/api/config", response_model=ConfigResponse)
    async def config():
        return ConfigResponse(default_user_id=os.getenv("MEMORYMATE_USER_ID", "priya"))

    @application.post("/api/chat", response_model=ChatResponse)
    def chat(request: Request, body: ChatRequest) -> ChatResponse:
        agent: MemoryMateAgent = request.app.state.agent
        try:
            result = agent.chat(body.message, user_id=body.user_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("chat failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return ChatResponse(
            response=result.text,
            memories_used=_to_memory_items(result.memories_used),
        )

    @application.get("/api/memories", response_model=MemoriesResponse)
    def list_memories(request: Request, user_id: str = Query(min_length=1)) -> MemoriesResponse:
        agent: MemoryMateAgent = request.app.state.agent
        try:
            memories = agent.memory.get_all(user_id=user_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("get_all failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return MemoriesResponse(
            user_id=user_id.strip().lower(),
            memories=_to_memory_items(memories),
        )

    return application


app = create_app()
