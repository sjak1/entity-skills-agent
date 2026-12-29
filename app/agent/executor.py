"""Stage-2 Isolated Skill Executor with least-privilege tool binding and bounded loop."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from app.guardrails.execution_guard import ExecutionGuardrail
from app.llm.factory import extract_text_content
from app.schemas import GuardrailEvent, ToolCallTrace, TraceStep
from app.skills.loader import SkillDefinition
from app.tools.entity_tools import select_allowed_tools

EXECUTOR_SYSTEM_WRAPPER = """You are an enterprise Entity Reference Data Assistant executing the `{skill_name}` skill.

CRITICAL RULES:
1. You MUST call at least one provided tool to verify every fact. Never answer from memory.
2. Follow the Markdown Skill Instructions below strictly.
3. Never fabricate entity names, IDs, or parent relationships not present in tool responses.
4. Keep your response concise, accurate, and directly grounded in the tool output.

--- SKILL SPECIFICATION ({source_file}) ---
{skill_body}
"""


@dataclass
class ExecutionResult:
    answer: str
    tool_calls: list[ToolCallTrace]
    guardrail_events: list[GuardrailEvent]
    trace_steps: list[TraceStep]
    input_tokens: int | None = None
    output_tokens: int | None = None


class SkillExecutor:
    """Runs a single Markdown skill inside a least-privilege, bounded tool-calling loop."""

    def __init__(
        self,
        llm: BaseChatModel,
        tool_registry: dict[str, BaseTool],
        execution_guardrail: ExecutionGuardrail,
        timeout_seconds: int = 30,
    ) -> None:
        self.llm = llm
        self.tool_registry = tool_registry
        self.execution_guardrail = execution_guardrail
        self.timeout_seconds = timeout_seconds

    def execute(self, skill: SkillDefinition, query: str) -> ExecutionResult:
        allowed_tools = select_allowed_tools(self.tool_registry, skill.allowed_tools)
        allowed_map = {t.name: t for t in allowed_tools}
        bound_llm = self.llm.bind_tools(allowed_tools)

        system_prompt = EXECUTOR_SYSTEM_WRAPPER.format(
            skill_name=skill.name,
            source_file=skill.source_file,
            skill_body=skill.body,
        )
        messages: list[BaseMessage] = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=query),
        ]

        tool_traces: list[ToolCallTrace] = []
        guard_events: list[GuardrailEvent] = []
        trace_steps: list[TraceStep] = []
        total_in_tokens = 0
        total_out_tokens = 0
        has_token_usage = False
        started_at = time.perf_counter()

        trace_steps.append(
            TraceStep(
                step=0,
                stage="stage2_load_skill",
                actor="system",
                summary=(
                    f"Loaded {skill.source_file} instructions and bound only allowed tools: "
                    f"{list(skill.allowed_tools)}"
                ),
                latency_ms=0.0,
                details={
                    "skill_file": skill.source_file,
                    "bound_tools": list(skill.allowed_tools),
                },
            )
        )

        # Bounded iteration loop (max_tool_calls + 1 final synthesis turn)
        max_steps = self.execution_guardrail.max_tool_calls + 2
        final_text = ""

        for _step in range(max_steps):
            if (time.perf_counter() - started_at) > self.timeout_seconds:
                guard_events.append(
                    GuardrailEvent(
                        layer="execution",
                        check="execution_timeout",
                        action="block",
                        reason=f"Agent execution exceeded timeout of {self.timeout_seconds}s.",
                    )
                )
                break

            t_llm = time.perf_counter()
            response = bound_llm.invoke(messages)
            llm_ms = round((time.perf_counter() - t_llm) * 1000, 2)
            messages.append(response)

            # Collect token usage when provided by AWS Bedrock / OpenAI
            usage = getattr(response, "usage_metadata", None)
            if isinstance(usage, dict):
                has_token_usage = True
                total_in_tokens += int(usage.get("input_tokens", 0) or 0)
                total_out_tokens += int(usage.get("output_tokens", 0) or 0)

            tool_calls = getattr(response, "tool_calls", None) or []
            if not tool_calls:
                final_text = extract_text_content(response.content)
                trace_steps.append(
                    TraceStep(
                        step=0,
                        stage="stage2_llm_synthesis",
                        actor="llm",
                        summary="LLM read tool JSON and synthesized the final grounded answer.",
                        latency_ms=llm_ms,
                        details={
                            "draft_answer_preview": final_text[:220],
                            "tokens": usage if isinstance(usage, dict) else None,
                        },
                    )
                )
                break

            trace_steps.append(
                TraceStep(
                    step=0,
                    stage="stage2_llm_tool_request",
                    actor="llm",
                    summary=(
                        "LLM returned structured tool-call JSON: "
                        + ", ".join(f"{tc.get('name')}({tc.get('args')})" for tc in tool_calls)
                    ),
                    latency_ms=llm_ms,
                    details={
                        "requested_tool_calls": [
                            {"name": tc.get("name"), "args": tc.get("args")} for tc in tool_calls
                        ],
                        "tokens": usage if isinstance(usage, dict) else None,
                    },
                )
            )

            blocked_by_guard = False
            for tc in tool_calls:
                tool_name = str(tc.get("name", ""))
                tool_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                tool_call_id = str(tc.get("id", f"call_{len(tool_traces) + 1}"))

                # Layer 2 defense-in-depth: validate allowlist & call budget BEFORE running
                allowed, event = self.execution_guardrail.validate_tool_call(
                    skill_name=skill.name,
                    tool_name=tool_name,
                    allowed_tools=skill.allowed_tools,
                    calls_executed=len(tool_traces),
                )
                guard_events.append(event)
                trace_steps.append(
                    TraceStep(
                        step=0,
                        stage="layer2_tool_allowlist",
                        actor="guardrail",
                        summary=f"Layer-2 check on '{tool_name}': {event.action.upper()} ({event.reason})",
                        latency_ms=event.latency_ms,
                        details=event.model_dump(),
                    )
                )

                if not allowed:
                    blocked_by_guard = True
                    messages.append(
                        ToolMessage(
                            tool_call_id=tool_call_id,
                            name=tool_name,
                            content=json.dumps({"status": "error", "error": event.reason}),
                        )
                    )
                    continue

                tool_fn = allowed_map[tool_name]
                t0 = time.perf_counter()
                try:
                    raw_result = tool_fn.invoke(tool_args)
                    parsed_result: dict[str, Any] = (
                        json.loads(raw_result)
                        if isinstance(raw_result, str)
                        else {"value": raw_result}
                    )
                except Exception as exc:
                    parsed_result = {"status": "error", "error": str(exc)}
                    raw_result = json.dumps(parsed_result)

                latency_ms = round((time.perf_counter() - t0) * 1000, 3)
                tool_traces.append(
                    ToolCallTrace(
                        tool_name=tool_name,
                        arguments=tool_args,
                        result=parsed_result,
                        latency_ms=latency_ms,
                    )
                )
                trace_steps.append(
                    TraceStep(
                        step=0,
                        stage="python_tool_execution",
                        actor="tool",
                        summary=(
                            f"Python ran {tool_name}({tool_args}) against SQLite -> "
                            f"status='{parsed_result.get('status')}'"
                        ),
                        latency_ms=latency_ms,
                        details={"arguments": tool_args, "result": parsed_result},
                    )
                )
                messages.append(
                    ToolMessage(
                        tool_call_id=tool_call_id,
                        name=tool_name,
                        content=raw_result
                        if isinstance(raw_result, str)
                        else json.dumps(parsed_result),
                    )
                )

            if blocked_by_guard and not tool_traces:
                # Unauthorized tool blocked before any valid tool ran -> stop immediately
                final_text = ""
                break

        if not final_text and messages and isinstance(messages[-1], AIMessage):
            final_text = extract_text_content(messages[-1].content)

        return ExecutionResult(
            answer=final_text,
            tool_calls=tool_traces,
            guardrail_events=guard_events,
            trace_steps=trace_steps,
            input_tokens=total_in_tokens if has_token_usage else None,
            output_tokens=total_out_tokens if has_token_usage else None,
        )
