"""Shared Pydantic schemas for API contracts, routing, tools, and guardrails."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


class EntityRecord(BaseModel):
    """Canonical representation of an entity in the reference registry."""

    entity_id: str
    legal_name: str
    country: str
    region_hq: str
    entity_type: str
    parent_id: str | None = None
    ultimate_parent_id: str | None = None
    client_type: str


class ResolutionCandidate(BaseModel):
    """A candidate entity returned by deterministic entity resolution."""

    entity_id: str
    legal_name: str
    entity_type: str
    country: str
    score: float = Field(ge=0.0, le=1.0)


class EntityResolutionResult(BaseModel):
    """Typed output of entity resolution (exact, fuzzy, ambiguous, or not_found)."""

    status: Literal["exact", "fuzzy", "ambiguous", "not_found"]
    query: str
    matched_entity: EntityRecord | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    candidates: list[ResolutionCandidate] = Field(default_factory=list)
    message: str


class ClosestParentResult(BaseModel):
    """Typed output of immediate (closest) parent lookup."""

    status: Literal["found", "root", "ambiguous", "not_found"]
    query: str
    match_type: Literal["exact", "fuzzy", "none"] = "none"
    match_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    entity: EntityRecord | None = None
    parent: EntityRecord | None = None
    candidates: list[ResolutionCandidate] = Field(default_factory=list)
    message: str


class OwnershipChainResult(BaseModel):
    """Typed output of recursive ownership chain & ultimate parent lookup."""

    status: Literal["found", "root", "ambiguous", "not_found"]
    query: str
    match_type: Literal["exact", "fuzzy", "none"] = "none"
    entity: EntityRecord | None = None
    chain: list[EntityRecord] = Field(default_factory=list)
    ultimate_parent: EntityRecord | None = None
    direct_children: list[EntityRecord] = Field(default_factory=list)
    candidates: list[ResolutionCandidate] = Field(default_factory=list)
    message: str


class EntitySearchResult(BaseModel):
    """Typed output of entity metadata/profile filtering."""

    status: Literal["found", "not_found"]
    filters: dict[str, str] = Field(default_factory=dict)
    count: int = 0
    entities: list[EntityRecord] = Field(default_factory=list)
    message: str


class RouteDecision(BaseModel):
    """Structured output produced by the Stage-1 Skill Router."""

    skill_name: str = Field(
        description="Name of the selected skill from the registry, or 'out_of_scope'."
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Routing confidence score between 0.0 and 1.0.",
    )
    reasoning: str = Field(
        description="Brief explanation of why this skill (or out_of_scope) was selected."
    )


class GuardrailEvent(BaseModel):
    """Structured audit record emitted by any guardrail layer."""

    layer: Literal["input", "execution", "output"]
    check: str
    action: Literal["pass", "redact", "block", "fallback"]
    reason: str
    latency_ms: float = 0.0


class ToolCallTrace(BaseModel):
    """Audit trace for a single Python tool invocation."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0


class TraceStep(BaseModel):
    """Single chronological hop in the end-to-end request lifecycle trace."""

    step: int
    stage: str
    actor: Literal["guardrail", "llm", "tool", "system"]
    summary: str
    latency_ms: float = 0.0
    details: dict[str, Any] = Field(default_factory=dict)


class UsageInfo(BaseModel):
    """Execution telemetry metadata for a query."""

    provider: str
    model_id: str
    total_latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: float = 0.0


class QueryRequest(BaseModel):
    """Incoming request payload for POST /api/v1/query."""

    query: str = Field(..., description="User question about entities, parents, or hierarchy.")
    session_id: str | None = Field(default=None, description="Optional client session identifier.")


class QueryResponse(BaseModel):
    """Structured response payload for POST /api/v1/query."""

    request_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: Literal["ok", "blocked", "out_of_scope", "error"] = "ok"
    answer: str
    skill: RouteDecision | None = None
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    guardrails: list[GuardrailEvent] = Field(default_factory=list)
    trace: list[TraceStep] = Field(default_factory=list)
    fallback_used: bool = False
    usage: UsageInfo


class SkillSummary(BaseModel):
    """Public metadata for a loaded Markdown skill."""

    name: str
    description: str
    version: str
    allowed_tools: list[str]
    examples: list[str]
    acceptance_criteria: list[str]
    source_file: str


class MetricsSummary(BaseModel):
    """Aggregated telemetry returned by GET /api/v1/metrics."""

    total_requests: int
    blocked_requests: int
    out_of_scope_requests: int
    fallback_count: int
    avg_latency_ms: float
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_estimated_cost_usd: float = 0.0
    skill_distribution: dict[str, int]
    guardrail_triggers: dict[str, int]
    recent_requests: list[dict[str, Any]]
