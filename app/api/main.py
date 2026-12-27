"""FastAPI application factory with lifespan, correlation IDs, rate limiting, and safe errors."""

from __future__ import annotations

import hmac
import logging
import time
import uuid
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from langchain_core.language_models.chat_models import BaseChatModel

from app.agent.orchestrator import AgentOrchestrator
from app.api.routes import router
from app.config import Settings, get_settings
from app.data.database import DatabaseManager
from app.data.repository import EntityRepository
from app.llm.factory import build_chat_model
from app.logging_config import configure_logging
from app.skills.loader import SkillRegistry

logger = logging.getLogger(__name__)


class SlidingWindowRateLimiter:
    """Lightweight in-memory sliding-window per-client rate limiter for API protection."""

    def __init__(self, max_requests: int, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, client_key: str) -> bool:
        now = time.monotonic()
        bucket = self._hits[client_key]
        while bucket and (now - bucket[0]) > self.window_seconds:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            return False
        bucket.append(now)
        return True


def create_app(
    *,
    settings: Settings | None = None,
    llm_override: BaseChatModel | None = None,
    model_id_override: str | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application (supports clean test DI overrides)."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        db = DatabaseManager(
            db_path=cfg.resolved_db_path,
            csv_path=cfg.resolved_csv_path,
        )
        seeded_count = db.initialize()
        repo = EntityRepository(db)

        skill_registry = SkillRegistry(cfg.resolved_skills_dir)
        skills = skill_registry.load_all()

        if llm_override is not None:
            llm = llm_override
            model_id = model_id_override or "override-llm"
        else:
            llm, model_id = build_chat_model(cfg)

        orchestrator = AgentOrchestrator(
            settings=cfg,
            repo=repo,
            skill_registry=skill_registry,
            llm=llm,
            model_id=model_id,
        )

        app.state.settings = cfg
        app.state.db = db
        app.state.repo = repo
        app.state.skill_registry = skill_registry
        app.state.orchestrator = orchestrator

        logger.info(
            "Entity Skills Agent started (entities=%d, skills=%s, provider=%s, model=%s)",
            seeded_count,
            list(skills.keys()),
            cfg.llm_provider,
            model_id,
        )
        yield

    app = FastAPI(
        title="Entity Skills Agent API",
        version="0.1.0",
        description=(
            "Production-ready skill-based LLM agent with LangChain, OpenAI via AWS Bedrock, "
            "layered guardrails, deterministic SQLite tools, and DeepEval (GEval)."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    limiter = SlidingWindowRateLimiter(max_requests=cfg.rate_limit_per_minute)

    @app.middleware("http")
    async def request_context_and_rate_limit(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = req_id

        # Optional API key authentication on /api/v1/* (keeps /health and /ready open for probes)
        if cfg.api_key and request.url.path.startswith("/api/v1/"):
            provided = request.headers.get("X-API-Key") or ""
            if not hmac.compare_digest(provided, cfg.api_key):
                return JSONResponse(
                    status_code=401,
                    content={
                        "request_id": req_id,
                        "error": "unauthorized",
                        "message": "Missing or invalid X-API-Key header.",
                    },
                    headers={"X-Request-ID": req_id},
                )

        # Rate-limit the inference endpoint only (keep health/monitoring probes open)
        if request.url.path == "/api/v1/query":
            client_ip = request.client.host if request.client else "unknown"
            if not limiter.allow(client_ip):
                return JSONResponse(
                    status_code=429,
                    content={
                        "request_id": req_id,
                        "error": "rate_limit_exceeded",
                        "message": "Too many requests. Please slow down and try again shortly.",
                    },
                    headers={"X-Request-ID": req_id},
                )

        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        logger.exception("Unhandled error for request_id=%s", req_id)
        return JSONResponse(
            status_code=500,
            content={
                "request_id": req_id,
                "error": "internal_server_error",
                "message": "An unexpected error occurred while processing your request.",
            },
            headers={"X-Request-ID": req_id},
        )

    app.include_router(router)
    return app


app = create_app()
