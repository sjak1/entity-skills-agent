"""Layer 2 — Execution Guardrails (Runtime containment inside Router & Executor).

Responsibilities:
1. Scope & routing confidence gate (`out_of_scope` or low confidence short-circuits).
2. Per-skill least-privilege tool allowlist (defense-in-depth check on every tool call).
3. Tool-call iteration cap to prevent infinite LLM loops / runaway token bills.
"""

from __future__ import annotations

import time

from app.schemas import GuardrailEvent, RouteDecision


class ExecutionGuardrail:
    """Enforces scope, least-privilege tool access, and execution budgets."""

    def __init__(
        self,
        confidence_threshold: float = 0.60,
        max_tool_calls: int = 4,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.max_tool_calls = max_tool_calls

    def validate_route(
        self,
        decision: RouteDecision,
        valid_skill_names: list[str],
    ) -> tuple[bool, GuardrailEvent, str | None]:
        """Verify the selected skill is valid, in-scope, and above confidence threshold."""
        t0 = time.perf_counter()

        if decision.skill_name == "greeting":
            event = GuardrailEvent(
                layer="execution",
                check="scope_gate",
                action="pass",
                reason="Routed to lightweight zero-tool greeting/onboarding handler.",
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            )
            return True, event, None

        if decision.skill_name == "out_of_scope":
            event = GuardrailEvent(
                layer="execution",
                check="scope_gate",
                action="block",
                reason=f"Router classified query as out_of_scope ({decision.reasoning}).",
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            )
            message = (
                "This request is outside the scope of the Entity Registry Agent. "
                "I can help you find closest parent companies, trace ownership hierarchies "
                "up to the ultimate parent, or inspect entity profiles and jurisdictions."
            )
            return False, event, message

        if decision.skill_name not in valid_skill_names:
            event = GuardrailEvent(
                layer="execution",
                check="scope_gate",
                action="block",
                reason=f"Router returned unknown skill '{decision.skill_name}'.",
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            )
            return (
                False,
                event,
                "Unable to route your request to a supported skill. Please rephrase your entity query.",
            )

        if decision.confidence < self.confidence_threshold:
            event = GuardrailEvent(
                layer="execution",
                check="routing_confidence",
                action="block",
                reason=(
                    f"Routing confidence {decision.confidence:.2f} is below threshold "
                    f"{self.confidence_threshold:.2f}."
                ),
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            )
            return (
                False,
                event,
                (
                    "I'm not confident which entity task you need. Please clarify whether you want "
                    "the closest parent company, full ownership hierarchy, or entity profile details."
                ),
            )

        event = GuardrailEvent(
            layer="execution",
            check="scope_gate",
            action="pass",
            reason=(
                f"Routed to skill '{decision.skill_name}' with confidence "
                f"{decision.confidence:.2f}."
            ),
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
        )
        return True, event, None

    def validate_tool_call(
        self,
        *,
        skill_name: str,
        tool_name: str,
        allowed_tools: tuple[str, ...],
        calls_executed: int,
    ) -> tuple[bool, GuardrailEvent]:
        """Verify tool is whitelisted for the active skill and within call budget."""
        t0 = time.perf_counter()

        if tool_name not in allowed_tools:
            return False, GuardrailEvent(
                layer="execution",
                check="tool_allowlist",
                action="block",
                reason=(
                    f"Tool '{tool_name}' is not allowed for skill '{skill_name}' "
                    f"(allowed: {list(allowed_tools)})."
                ),
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            )

        if calls_executed >= self.max_tool_calls:
            return False, GuardrailEvent(
                layer="execution",
                check="tool_call_budget",
                action="block",
                reason=(
                    f"Tool call budget exceeded ({calls_executed}/{self.max_tool_calls} calls)."
                ),
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            )

        return True, GuardrailEvent(
            layer="execution",
            check="tool_allowlist",
            action="pass",
            reason=f"Tool '{tool_name}' authorized for skill '{skill_name}'.",
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
        )
