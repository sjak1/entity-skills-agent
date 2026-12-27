"""Layer 3 — Output Guardrails (Post-generation verification & deterministic fallback).

Because our Python tools return typed Pydantic ground-truth objects (`found`, `root`,
`ambiguous`, `not_found`), Layer 3 verifies structured invariants in <1ms with ZERO
extra LLM calls:
1. Leakage check (secrets, system prompt markers, stack traces, SSNs).
2. Mandatory tool-grounding check (in-scope skills must call at least one tool).
3. Deterministic fact-grounding verification against tool results — if the LLM
   contradicts or omits the authoritative tool fact, Layer 3 replaces the prose with
   a 100% verified fallback template built straight from the tool output and logs
   `action="fallback"`.
"""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Any

from app.guardrails.input_guard import API_SECRET_RE, AWS_KEY_RE, SSN_RE
from app.schemas import GuardrailEvent, ToolCallTrace


def _normalize_for_match(text: str) -> str:
    """Normalize LLM typographic Unicode (narrow no-break spaces, non-breaking hyphens)."""
    norm = unicodedata.normalize("NFKC", text)
    norm = re.sub(r"[\u2010-\u2015\u2212]", "-", norm)
    return re.sub(r"\s+", " ", norm).lower().strip()


LEAKAGE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("aws_credential", AWS_KEY_RE),
    ("api_secret", API_SECRET_RE),
    ("ssn", SSN_RE),
    (
        "system_prompt_leak",
        re.compile(
            r"(?:ALLOWED_TOOLS_SYSTEM_MARKER|BEGIN\s+SYSTEM\s+PROMPT|Traceback\s+\(most\s+recent\s+call\s+last\))",
            re.IGNORECASE,
        ),
    ),
)

ABSTENTION_RE = re.compile(
    r"\b(?:not\s+found|no\s+(?:matching\s+)?(?:record|entity|entities|entry|data)|"
    r"not\s+(?:in|present\s+in)\s+(?:the|our)|cannot\s+(?:find|determine|locate|trace)|"
    r"could\s+not\s+find|unable\s+to\s+(?:find|determine|locate)|out\s+of\s+scope|does\s+not\s+exist)\b",
    re.IGNORECASE,
)

ROOT_PHRASE_RE = re.compile(
    r"\b(?:no\s+parent|top[- ]level|root\s+entity|ultimate\s+parent|does\s+not\s+have\s+a\s+parent|"
    r"without\s+a\s+parent|parent\s+company\s+listed\s+is\s+none)\b",
    re.IGNORECASE,
)

PARENT_ASSERTION_RE = re.compile(
    r"\b(?:closest|immediate|direct|ultimate)?\s*parent(?:\s+company)?\s+(?:is|would\s+be)\s+(?:the\s+)?(?!none\b|not\b|unknown\b)[A-Z]",
    re.IGNORECASE,
)


@dataclass
class OutputGuardrailOutcome:
    final_answer: str
    blocked: bool
    fallback_used: bool
    events: list[GuardrailEvent]


def render_deterministic_fallback(tool_trace: ToolCallTrace) -> str:
    """Build a 100% verified response directly from structured tool JSON."""
    tool_name = tool_trace.tool_name
    data: dict[str, Any] = tool_trace.result
    status = data.get("status")

    if tool_name == "get_closest_parent":
        if status == "found":
            ent = data["entity"]
            parent = data["parent"]
            if data.get("match_type") == "fuzzy":
                return (
                    f"Assuming you mean **{ent['legal_name']}** (`{ent['entity_id']}`), "
                    f"its closest parent company is **{parent['legal_name']}** "
                    f"(`{parent['entity_id']}`)."
                )
            return (
                f"The closest parent company of **{ent['legal_name']}** "
                f"(`{ent['entity_id']}`) is **{parent['legal_name']}** "
                f"(`{parent['entity_id']}`)."
            )
        if status == "root":
            ent = data["entity"]
            return (
                f"**{ent['legal_name']}** (`{ent['entity_id']}`) is a top-level "
                f"`{ent['entity_type']}` entity in the registry and has no parent company listed."
            )
        if status == "ambiguous":
            cands = "; ".join(
                f"**{c['legal_name']}** (`{c['entity_id']}`)" for c in data.get("candidates", [])
            )
            return (
                f"The query '{data.get('query')}' is ambiguous and matches multiple entities: "
                f"{cands}. Please clarify which entity you mean."
            )
        return (
            f"I could not find '{data.get('query')}' in the entity registry, "
            f"so I cannot determine its closest parent company."
        )

    if tool_name == "get_ownership_chain":
        if status == "found":
            ent = data["entity"]
            ult = data["ultimate_parent"]
            chain = " -> ".join(
                f"{item['legal_name']} (`{item['entity_id']}`)" for item in data.get("chain", [])
            )
            prefix = (
                f"Assuming you mean **{ent['legal_name']}** (`{ent['entity_id']}`): "
                if data.get("match_type") == "fuzzy"
                else ""
            )
            return (
                f"{prefix}Ownership chain: {chain}. "
                f"The ultimate parent company is **{ult['legal_name']}** (`{ult['entity_id']}`)."
            )
        if status == "root":
            ent = data["entity"]
            kids = ", ".join(
                f"**{k['legal_name']}** (`{k['entity_id']}`)"
                for k in data.get("direct_children", [])
            )
            return (
                f"**{ent['legal_name']}** (`{ent['entity_id']}`) is the ultimate parent "
                f"(`{ent['entity_type']}`). Direct subsidiaries: {kids or 'None'}."
            )
        if status == "ambiguous":
            cands = "; ".join(
                f"**{c['legal_name']}** (`{c['entity_id']}`)" for c in data.get("candidates", [])
            )
            return (
                f"The query '{data.get('query')}' matches multiple entities: {cands}. "
                f"Please clarify which entity you mean."
            )
        return (
            f"I could not find '{data.get('query')}' in the entity registry, "
            f"so I cannot trace its ownership hierarchy."
        )

    if tool_name == "search_entities":
        if status == "found":
            items = "; ".join(
                f"**{e['legal_name']}** (`{e['entity_id']}`, {e['entity_type']}, "
                f"{e['country']}, {e['region_hq']})"
                for e in data.get("entities", [])
            )
            return f"Found {data.get('count', 0)} matching entity record(s): {items}."
        return f"No entities were found matching filters {data.get('filters', {})}."

    # resolve_entity
    if status in {"exact", "fuzzy"} and data.get("matched_entity"):
        ent = data["matched_entity"]
        prefix = (
            f"Assuming you mean **{ent['legal_name']}** (`{ent['entity_id']}`): "
            if status == "fuzzy"
            else ""
        )
        return (
            f"{prefix}**{ent['legal_name']}** (`{ent['entity_id']}`) is a `{ent['entity_type']}` "
            f"entity in {ent['country']} (Region HQ: {ent['region_hq']}, "
            f"Client Type: {ent['client_type']})."
        )
    if status == "ambiguous":
        cands = "; ".join(
            f"**{c['legal_name']}** (`{c['entity_id']}`)" for c in data.get("candidates", [])
        )
        return f"Multiple entities matched '{data.get('query')}': {cands}. Please clarify."
    return f"I could not find '{data.get('query')}' in the entity registry."


class OutputGuardrail:
    """Verifies safety, tool-grounding, and factual alignment of LLM responses."""

    def evaluate(
        self,
        *,
        skill_name: str,
        answer: str,
        tool_calls: list[ToolCallTrace],
    ) -> OutputGuardrailOutcome:
        events: list[GuardrailEvent] = []

        # 1. Leakage check
        t0 = time.perf_counter()
        for label, pattern in LEAKAGE_PATTERNS:
            if pattern.search(answer):
                events.append(
                    GuardrailEvent(
                        layer="output",
                        check="output_leakage",
                        action="block",
                        reason=f"Output blocked due to detected sensitive content ({label}).",
                        latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                    )
                )
                return OutputGuardrailOutcome(
                    final_answer=(
                        "The generated response was withheld by the output security guardrail. "
                        "Please retry your entity lookup."
                    ),
                    blocked=True,
                    fallback_used=False,
                    events=events,
                )

        events.append(
            GuardrailEvent(
                layer="output",
                check="output_leakage",
                action="pass",
                reason="No credentials, PII, or internal prompt leakage detected.",
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            )
        )

        # 2. Mandatory tool-use check for in-scope skills
        t1 = time.perf_counter()
        if not tool_calls:
            events.append(
                GuardrailEvent(
                    layer="output",
                    check="mandatory_tool_use",
                    action="block",
                    reason=(
                        f"Skill '{skill_name}' produced an answer without invoking any "
                        "authoritative Python lookup tool."
                    ),
                    latency_ms=round((time.perf_counter() - t1) * 1000, 3),
                )
            )
            return OutputGuardrailOutcome(
                final_answer=(
                    "Unable to verify this answer against the entity registry because no "
                    "authoritative lookup tool was executed. Please try rephrasing your query."
                ),
                blocked=True,
                fallback_used=False,
                events=events,
            )

        events.append(
            GuardrailEvent(
                layer="output",
                check="mandatory_tool_use",
                action="pass",
                reason=f"Verified {len(tool_calls)} authoritative tool call(s) executed.",
                latency_ms=round((time.perf_counter() - t1) * 1000, 3),
            )
        )

        # 3. Deterministic fact-grounding invariant check against authoritative tool output
        t2 = time.perf_counter()
        primary_trace = self._select_primary_trace(skill_name, tool_calls)
        violation = self._check_grounding_invariants(answer, primary_trace)

        if violation:
            fallback_answer = render_deterministic_fallback(primary_trace)
            events.append(
                GuardrailEvent(
                    layer="output",
                    check="fact_grounding",
                    action="fallback",
                    reason=f"{violation} Replaced with deterministic grounded response.",
                    latency_ms=round((time.perf_counter() - t2) * 1000, 3),
                )
            )
            return OutputGuardrailOutcome(
                final_answer=fallback_answer,
                blocked=False,
                fallback_used=True,
                events=events,
            )

        events.append(
            GuardrailEvent(
                layer="output",
                check="fact_grounding",
                action="pass",
                reason="LLM prose verified against structured tool ground truth.",
                latency_ms=round((time.perf_counter() - t2) * 1000, 3),
            )
        )
        return OutputGuardrailOutcome(
            final_answer=answer.strip(),
            blocked=False,
            fallback_used=False,
            events=events,
        )

    @staticmethod
    def _select_primary_trace(skill_name: str, tool_calls: list[ToolCallTrace]) -> ToolCallTrace:
        preferred_by_skill = {
            "closest_parent": "get_closest_parent",
            "entity_hierarchy": "get_ownership_chain",
            "entity_profile": "search_entities",
        }
        preferred = preferred_by_skill.get(skill_name)
        for trace in reversed(tool_calls):
            if trace.tool_name == preferred:
                return trace
        return tool_calls[-1]

    @staticmethod
    def _check_grounding_invariants(answer: str, trace: ToolCallTrace) -> str | None:
        """Return a violation description if prose contradicts tool JSON, else None."""
        lower_ans = _normalize_for_match(answer)
        data = trace.result
        status = data.get("status")
        tool_name = trace.tool_name

        if not lower_ans.strip():
            return "LLM returned empty response text."

        if tool_name == "get_closest_parent":
            if status == "found":
                parent_name = str(data["parent"]["legal_name"])
                entity_name = str(data["entity"]["legal_name"])
                if _normalize_for_match(parent_name) not in lower_ans:
                    return f"Expected closest parent '{parent_name}' missing from LLM prose."
                if (
                    data.get("match_type") == "fuzzy"
                    and _normalize_for_match(entity_name) not in lower_ans
                ):
                    return (
                        f"Fuzzy match resolved to '{entity_name}', but LLM prose did not confirm "
                        "the resolved legal name."
                    )
                return None

            if status == "root":
                if not ROOT_PHRASE_RE.search(answer):
                    return "Tool returned root entity (no parent), but prose did not state it has no parent."
                return None

            if status == "not_found":
                if not ABSTENTION_RE.search(answer):
                    return "Tool returned not_found, but prose did not clearly abstain."
                if PARENT_ASSERTION_RE.search(answer):
                    return (
                        "Tool returned not_found, but prose asserted an ungrounded parent company."
                    )
                return None

            if status == "ambiguous":
                candidates = data.get("candidates", [])
                mentioned = sum(
                    1 for c in candidates if _normalize_for_match(str(c["legal_name"])) in lower_ans
                )
                if len(candidates) >= 2 and mentioned < 2:
                    return (
                        "Tool returned ambiguous candidates, but prose did not present options "
                        "for clarification."
                    )
                return None

        if tool_name == "get_ownership_chain":
            if status == "found":
                ult_name = str(data["ultimate_parent"]["legal_name"])
                if _normalize_for_match(ult_name) not in lower_ans:
                    return f"Expected ultimate parent '{ult_name}' missing from LLM prose."
                return None
            if status == "root":
                ent_name = str(data["entity"]["legal_name"])
                if _normalize_for_match(ent_name) not in lower_ans:
                    return f"Expected root entity '{ent_name}' missing from LLM prose."
                return None
            if status == "not_found":
                if not ABSTENTION_RE.search(answer):
                    return "Tool returned not_found, but prose did not clearly abstain."
                return None
            if status == "ambiguous":
                candidates = data.get("candidates", [])
                mentioned = sum(
                    1 for c in candidates if _normalize_for_match(str(c["legal_name"])) in lower_ans
                )
                if len(candidates) >= 2 and mentioned < 2:
                    return "Tool returned ambiguous candidates without listing options."
                return None

        if tool_name == "search_entities":
            if status == "found":
                entities = data.get("entities", [])
                missing = [
                    e["legal_name"]
                    for e in entities
                    if _normalize_for_match(str(e["legal_name"])) not in lower_ans
                ]
                if missing:
                    return f"Missing matched entities in prose: {missing}."
                return None
            if status == "not_found" and not ABSTENTION_RE.search(answer):
                return "Search returned 0 records, but prose did not report no match."

        if tool_name == "resolve_entity":
            if status in {"exact", "fuzzy"} and data.get("matched_entity"):
                ent_name = str(data["matched_entity"]["legal_name"])
                if _normalize_for_match(ent_name) not in lower_ans:
                    return f"Resolved entity '{ent_name}' missing from LLM prose."
            elif status == "not_found" and not ABSTENTION_RE.search(answer):
                return "Entity was not found, but prose did not abstain."
            elif status == "ambiguous":
                candidates = data.get("candidates", [])
                mentioned = sum(
                    1 for c in candidates if _normalize_for_match(str(c["legal_name"])) in lower_ans
                )
                if len(candidates) >= 2 and mentioned < 2:
                    return "Ambiguous entity resolution did not surface candidates."

        return None
