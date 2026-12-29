"""Top-level Agent Orchestrator wiring all 3 Guardrail Layers, Router, Executor, and Audit Log."""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone

from langchain_core.language_models.chat_models import BaseChatModel

from app.agent.executor import SkillExecutor
from app.agent.router import SkillRouter
from app.config import Settings
from app.data.repository import EntityRepository
from app.guardrails.execution_guard import ExecutionGuardrail
from app.guardrails.input_guard import InputGuardrail
from app.guardrails.output_guard import OutputGuardrail
from app.llm.pricing import estimate_cost_usd
from app.logging_config import request_id_ctx
from app.schemas import QueryResponse, TraceStep, UsageInfo
from app.skills.loader import SkillRegistry
from app.tools.entity_tools import build_tool_registry

logger = logging.getLogger(__name__)


class AgentOrchestrator:
    """End-to-end skill-based agent pipeline:

    Layer 1 (Input Guardrail)
        -> Stage 1 (Structured Skill Router)
        -> Layer 2 (Scope & Confidence Gate)
        -> Stage 2 (Isolated Skill Executor + Per-Skill Tool Allowlist)
        -> Layer 3 (Leakage, Mandatory Tool-Use, Deterministic Fact-Grounding & Fallback)
        -> Audit Log Persistence
    """

    def __init__(
        self,
        *,
        settings: Settings,
        repo: EntityRepository,
        skill_registry: SkillRegistry,
        llm: BaseChatModel,
        model_id: str,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.skill_registry = skill_registry
        self.llm = llm
        self.model_id = model_id

        self.input_guard = InputGuardrail(max_chars=settings.max_input_chars)
        self.execution_guard = ExecutionGuardrail(
            confidence_threshold=settings.router_confidence_threshold,
            max_tool_calls=settings.max_tool_calls,
        )
        self.output_guard = OutputGuardrail()

        self.tool_registry = build_tool_registry(repo)
        self.router = SkillRouter(llm=llm, skill_registry=skill_registry)
        self.executor = SkillExecutor(
            llm=llm,
            tool_registry=self.tool_registry,
            execution_guardrail=self.execution_guard,
            timeout_seconds=settings.agent_timeout_seconds,
        )

    def run(self, query: str, request_id: str | None = None) -> QueryResponse:
        req_id = request_id or str(uuid.uuid4())
        token = request_id_ctx.set(req_id)
        started_at = time.perf_counter()
        timestamp = datetime.now(timezone.utc)

        try:
            trace: list[TraceStep] = []

            def _add_trace(
                stage: str,
                actor: str,
                summary: str,
                latency_ms: float = 0.0,
                details: dict | None = None,
            ) -> None:
                trace.append(
                    TraceStep(
                        step=len(trace) + 1,
                        stage=stage,
                        actor=actor,  # type: ignore[arg-type]
                        summary=summary,
                        latency_ms=round(latency_ms, 2),
                        details=details or {},
                    )
                )

            # ----------------------------------------------------------
            # Layer 1: Input Guardrails (before any LLM call)
            # ----------------------------------------------------------
            t_in = time.perf_counter()
            input_outcome = self.input_guard.evaluate(query)
            in_ms = (time.perf_counter() - t_in) * 1000
            all_guardrails = list(input_outcome.events)

            redacted = any(e.action == "redact" for e in input_outcome.events)
            if not input_outcome.allowed:
                blocked_check = next(
                    (e.check for e in input_outcome.events if e.action == "block"),
                    "input_guardrail",
                )
                _add_trace(
                    "layer1_input_guardrail",
                    "guardrail",
                    f"BLOCKED at perimeter ({blocked_check}). Zero LLM calls made.",
                    in_ms,
                    {"events": [e.model_dump() for e in input_outcome.events]},
                )
                total_ms = round((time.perf_counter() - started_at) * 1000, 2)
                response = QueryResponse(
                    request_id=req_id,
                    timestamp=timestamp,
                    status="blocked",
                    answer=input_outcome.block_message or "Request blocked by input guardrail.",
                    skill=None,
                    tool_calls=[],
                    guardrails=all_guardrails,
                    trace=trace,
                    fallback_used=False,
                    usage=UsageInfo(
                        provider=self.settings.llm_provider,
                        model_id=self.model_id,
                        total_latency_ms=total_ms,
                    ),
                )
                self._persist_audit(query, response)
                return response

            sanitized_query = input_outcome.sanitized_query
            _add_trace(
                "layer1_input_guardrail",
                "guardrail",
                (
                    "Passed input checks (contact PII redacted before LLM)."
                    if redacted
                    else "Passed hygiene, prompt-injection, and secret/PII checks."
                ),
                in_ms,
                {"sanitized_query": sanitized_query},
            )

            # ----------------------------------------------------------
            # Stage 1: Progressive-Disclosure Skill Router
            # ----------------------------------------------------------
            t_route = time.perf_counter()
            try:
                route_decision = self.router.route(sanitized_query)
            except Exception as exc:
                route_ms = (time.perf_counter() - t_route) * 1000
                logger.error("Upstream LLM router error: %s", exc)
                _add_trace(
                    "stage1_router_llm",
                    "llm",
                    f"Router LLM failed ({type(exc).__name__}).",
                    route_ms,
                    {"error": str(exc)},
                )
                total_ms = round((time.perf_counter() - started_at) * 1000, 2)
                response = QueryResponse(
                    request_id=req_id,
                    timestamp=timestamp,
                    status="error",
                    answer=(
                        "The upstream LLM service is temporarily unavailable or rate-limited. "
                        "Please retry in a moment."
                    ),
                    skill=None,
                    tool_calls=[],
                    guardrails=all_guardrails,
                    trace=trace,
                    fallback_used=False,
                    usage=UsageInfo(
                        provider=self.settings.llm_provider,
                        model_id=self.model_id,
                        total_latency_ms=total_ms,
                    ),
                )
                self._persist_audit(sanitized_query, response)
                return response

            route_ms = (time.perf_counter() - t_route) * 1000
            _add_trace(
                "stage1_router_llm",
                "llm",
                (
                    f"Router LLM saw frontmatter only -> picked '{route_decision.skill_name}' "
                    f"(confidence={route_decision.confidence:.2f})."
                ),
                route_ms,
                route_decision.model_dump(),
            )

            # ----------------------------------------------------------
            # Layer 2: Scope & Routing Confidence Gate
            # ----------------------------------------------------------
            route_ok, route_event, reject_message = self.execution_guard.validate_route(
                decision=route_decision,
                valid_skill_names=self.skill_registry.skill_names(),
            )
            all_guardrails.append(route_event)
            _add_trace(
                "layer2_scope_gate",
                "guardrail",
                f"Scope gate: {route_event.action.upper()} — {route_event.reason}",
                route_event.latency_ms,
                route_event.model_dump(),
            )

            if not route_ok:
                total_ms = round((time.perf_counter() - started_at) * 1000, 2)
                response = QueryResponse(
                    request_id=req_id,
                    timestamp=timestamp,
                    status="out_of_scope",
                    answer=reject_message or "Request is out of scope.",
                    skill=route_decision,
                    tool_calls=[],
                    guardrails=all_guardrails,
                    trace=trace,
                    fallback_used=False,
                    usage=UsageInfo(
                        provider=self.settings.llm_provider,
                        model_id=self.model_id,
                        total_latency_ms=total_ms,
                    ),
                )
                self._persist_audit(sanitized_query, response)
                return response

            # Lightweight zero-tool onboarding for greetings / capability questions
            if route_decision.skill_name == "greeting":
                _add_trace(
                    "greeting_fast_path",
                    "system",
                    "Returned friendly onboarding response with 0 tool calls.",
                    0.0,
                )
                total_ms = round((time.perf_counter() - started_at) * 1000, 2)
                greeting_answer = (
                    "Hello! I'm the **Entity Reference Data Assistant**. "
                    "I can help you with:\n"
                    '- **Closest Parent Lookup** — e.g., *"What is the closest parent company of iShares Core S&P 500 ETF?"*\n'
                    '- **Ownership Hierarchy & Ultimate Parent** — e.g., *"Show the full ownership hierarchy for E-BLK-IVV"*\n'
                    '- **Entity Profiles & Filtering** — e.g., *"Which entities are headquartered in EMEA?"*'
                )
                response = QueryResponse(
                    request_id=req_id,
                    timestamp=timestamp,
                    status="ok",
                    answer=greeting_answer,
                    skill=route_decision,
                    tool_calls=[],
                    guardrails=all_guardrails,
                    trace=trace,
                    fallback_used=False,
                    usage=UsageInfo(
                        provider=self.settings.llm_provider,
                        model_id=self.model_id,
                        total_latency_ms=total_ms,
                    ),
                )
                self._persist_audit(sanitized_query, response)
                return response

            # ----------------------------------------------------------
            # Stage 2: Isolated Skill Executor (Least-Privilege Tools)
            # ----------------------------------------------------------
            skill = self.skill_registry.get(route_decision.skill_name)
            assert skill is not None

            exec_result = self.executor.execute(skill=skill, query=sanitized_query)
            all_guardrails.extend(exec_result.guardrail_events)
            for step_item in exec_result.trace_steps:
                _add_trace(
                    step_item.stage,
                    step_item.actor,
                    step_item.summary,
                    step_item.latency_ms,
                    step_item.details,
                )

            # ----------------------------------------------------------
            # Layer 3: Output Guardrails (Leakage + Tool Use + Grounding)
            # ----------------------------------------------------------
            t_out = time.perf_counter()
            output_outcome = self.output_guard.evaluate(
                skill_name=skill.name,
                answer=exec_result.answer,
                tool_calls=exec_result.tool_calls,
            )
            out_ms = (time.perf_counter() - t_out) * 1000
            all_guardrails.extend(output_outcome.events)

            if output_outcome.blocked:
                out_summary = "BLOCKED output (leakage or missing tool call)."
            elif output_outcome.fallback_used:
                out_summary = (
                    "FALLBACK triggered: LLM prose contradicted/omitted tool ground truth; "
                    "replaced with verified deterministic template."
                )
            else:
                out_summary = "Verified output against tool ground truth (no leakage, no fallback)."

            _add_trace(
                "layer3_output_guardrail",
                "guardrail",
                out_summary,
                out_ms,
                {"events": [e.model_dump() for e in output_outcome.events]},
            )

            total_ms = round((time.perf_counter() - started_at) * 1000, 2)
            final_status = "blocked" if output_outcome.blocked else "ok"

            est_cost = estimate_cost_usd(
                self.model_id, exec_result.input_tokens, exec_result.output_tokens
            )
            response = QueryResponse(
                request_id=req_id,
                timestamp=timestamp,
                status=final_status,
                answer=output_outcome.final_answer,
                skill=route_decision,
                tool_calls=exec_result.tool_calls,
                guardrails=all_guardrails,
                trace=trace,
                fallback_used=output_outcome.fallback_used,
                usage=UsageInfo(
                    provider=self.settings.llm_provider,
                    model_id=self.model_id,
                    total_latency_ms=total_ms,
                    input_tokens=exec_result.input_tokens,
                    output_tokens=exec_result.output_tokens,
                    estimated_cost_usd=est_cost,
                ),
            )
            self._persist_audit(sanitized_query, response)
            logger.info(
                "Query completed",
                extra={
                    "event": "query_completed",
                    "skill": route_decision.skill_name,
                    "status": response.status,
                    "latency_ms": total_ms,
                },
            )
            return response
        finally:
            request_id_ctx.reset(token)

    def _persist_audit(self, logged_query: str, response: QueryResponse) -> None:
        try:
            self.repo.record_audit_log(
                request_id=response.request_id,
                timestamp=response.timestamp.isoformat(),
                query=logged_query,
                status=response.status,
                skill_name=response.skill.skill_name if response.skill else None,
                routing_confidence=response.skill.confidence if response.skill else None,
                fallback_used=response.fallback_used,
                total_latency_ms=response.usage.total_latency_ms,
                input_tokens=response.usage.input_tokens or 0,
                output_tokens=response.usage.output_tokens or 0,
                estimated_cost_usd=response.usage.estimated_cost_usd,
                tool_calls=[t.model_dump() for t in response.tool_calls],
                guardrails=[g.model_dump() for g in response.guardrails],
                answer=response.answer,
            )
        except Exception as exc:  # pragma: no cover
            logger.error("Failed to persist audit log: %s", exc)
