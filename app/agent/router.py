"""Stage-1 Skill Router using progressive disclosure and structured output.

Only lightweight skill metadata (YAML frontmatter: name, description, examples)
is injected into the router prompt. Full Markdown skill instructions are never
loaded until a skill is selected and cleared by Layer-2 execution guardrails.
"""

from __future__ import annotations

import json
import logging
import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.llm.factory import extract_text_content
from app.schemas import RouteDecision
from app.skills.loader import SkillRegistry

logger = logging.getLogger(__name__)
JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)

ROUTER_SYSTEM_TEMPLATE = """You are a strict skill router for a financial Entity Reference Data Assistant.

Your ONLY job is to select the single most appropriate skill for the user's query from the catalog below, OR return `out_of_scope` if the query is not about corporate entities, parent companies, ownership hierarchies, or entity registry metadata.

Routing rules:
- Choose `closest_parent` when the user asks for the immediate / closest / direct parent company of an entity (or whether an entity has a parent).
- Choose `entity_hierarchy` when the user asks for the ULTIMATE parent company, the full multi-level ownership chain, corporate hierarchy, or direct subsidiaries/children.
- Choose `entity_profile` when the user asks for entity metadata (country, region HQ, entity type, client type) or wants to list/filter entities in the registry.
- Choose `greeting` ONLY for simple conversational greetings, thanks, or capability/help questions (e.g., "hi", "hello", "hey", "what can you do?", "help", "thanks").
- Choose `out_of_scope` for anything unrelated to the entity registry (weather, stock prices, creative writing, general trivia, coding, etc.).
- Even if an entity name might not exist in the dataset (e.g., "BlackRock Japan" or "Vanguard S&P 500 ETF"), STILL route to the matching entity skill (`closest_parent` / `entity_hierarchy` / `entity_profile`) so the authoritative lookup tool can verify and abstain properly.

Available Skills:
{catalog}
- skill_name: greeting
  description: Conversational greeting, thanks, or question asking what this assistant can do.
- skill_name: out_of_scope
  description: Request is unrelated to entity parent lookups, ownership hierarchies, or entity registry metadata.
"""


class SkillRouter:
    """Routes user requests to a registered Markdown skill or `out_of_scope`."""

    def __init__(self, llm: BaseChatModel, skill_registry: SkillRegistry) -> None:
        self.llm = llm
        self.skill_registry = skill_registry
        try:
            self._structured_llm = llm.with_structured_output(
                RouteDecision, method="function_calling"
            )
        except TypeError:
            self._structured_llm = llm.with_structured_output(RouteDecision)

    def route(self, query: str) -> RouteDecision:
        catalog = self.skill_registry.render_router_catalog()
        messages = [
            SystemMessage(content=ROUTER_SYSTEM_TEMPLATE.format(catalog=catalog)),
            HumanMessage(content=query),
        ]

        try:
            decision = self._structured_llm.invoke(messages)
            if isinstance(decision, RouteDecision):
                return decision
            if isinstance(decision, dict):
                return RouteDecision.model_validate(decision)
        except Exception as exc:
            # Propagate real upstream AWS/network/throttling failures so they are
            # surfaced as status="error" rather than falsely masked as out_of_scope.
            err_name = type(exc).__name__
            if err_name in {"ThrottlingException", "AccessDeniedException", "ClientError"} or (
                "ThrottlingException" in str(exc) or "AccessDeniedException" in str(exc)
            ):
                raise

            logger.warning("Structured router failed (%s); falling back to JSON prompt parse", exc)
            json_prompt = [
                SystemMessage(
                    content=ROUTER_SYSTEM_TEMPLATE.format(catalog=catalog)
                    + '\nRespond with ONLY valid JSON: {"skill_name": "...", "confidence": 0.95, "reasoning": "..."}'
                ),
                HumanMessage(content=query),
            ]
            raw_resp = self.llm.invoke(json_prompt)
            raw_text = extract_text_content(raw_resp.content)
            match = JSON_BLOCK_RE.search(raw_text)
            if match:
                return RouteDecision.model_validate(json.loads(match.group(0)))

        return RouteDecision(
            skill_name="out_of_scope",
            confidence=0.0,
            reasoning="Router failed to produce a valid structured RouteDecision.",
        )
