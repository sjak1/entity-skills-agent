"""Versioned API routes for querying the agent, inspecting skills/entities, and monitoring."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.agent.orchestrator import AgentOrchestrator
from app.data.database import DatabaseManager
from app.data.repository import EntityRepository
from app.schemas import (
    EntityRecord,
    MetricsSummary,
    QueryRequest,
    QueryResponse,
    SkillSummary,
)
from app.skills.loader import SkillRegistry

router = APIRouter()


@router.get("/health", tags=["system"])
def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@router.get("/ready", tags=["system"])
def ready(request: Request) -> dict[str, object]:
    """Readiness probe verifying SQLite database, loaded skills, and LLM config."""
    db: DatabaseManager = request.app.state.db
    skill_registry: SkillRegistry = request.app.state.skill_registry
    orchestrator: AgentOrchestrator = request.app.state.orchestrator

    db_ok = db.health_check()
    skills_loaded = skill_registry.skill_names()

    return {
        "status": "ready" if (db_ok and skills_loaded) else "degraded",
        "database_ok": db_ok,
        "skills_loaded": skills_loaded,
        "llm_provider": orchestrator.settings.llm_provider,
        "model_id": orchestrator.model_id,
    }


@router.post("/api/v1/query", response_model=QueryResponse, tags=["agent"])
def query_agent(payload: QueryRequest, request: Request) -> QueryResponse:
    """Execute the full layered-guardrail skill agent pipeline on a user query."""
    orchestrator: AgentOrchestrator = request.app.state.orchestrator
    request_id = getattr(request.state, "request_id", None)
    return orchestrator.run(query=payload.query, request_id=request_id)


@router.get("/api/v1/skills", response_model=list[SkillSummary], tags=["introspection"])
def list_skills(request: Request) -> list[SkillSummary]:
    """Return metadata, allowed tools, and acceptance criteria for all loaded Markdown skills."""
    skill_registry: SkillRegistry = request.app.state.skill_registry
    return [skill.to_summary() for skill in skill_registry.list_skills()]


@router.get("/api/v1/entities", response_model=list[EntityRecord], tags=["introspection"])
def list_entities(request: Request) -> list[EntityRecord]:
    """Return all entity records stored in the SQLite reference registry."""
    repo: EntityRepository = request.app.state.repo
    return repo.list_all()


@router.get("/api/v1/metrics", response_model=MetricsSummary, tags=["monitoring"])
def get_metrics(request: Request, limit: int = 25) -> MetricsSummary:
    """Return aggregated telemetry, guardrail triggers, and recent request traces."""
    repo: EntityRepository = request.app.state.repo
    bounded_limit = max(1, min(limit, 100))
    return repo.get_metrics_summary(recent_limit=bounded_limit)
