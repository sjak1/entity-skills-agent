"""LangChain tool definitions wrapping deterministic EntityRepository queries.

The LLM NEVER writes raw SQL. Every tool enforces strict Pydantic input schemas
and delegates to parameterized SQLite queries in EntityRepository.
"""

from __future__ import annotations

import json
from typing import Literal

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from app.data.repository import EntityRepository


class EntityQueryInput(BaseModel):
    entity_query: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Entity legal name, partial name, ticker/code, or entity_id (e.g. 'E-BLK-IVV').",
    )


class EntitySearchInput(BaseModel):
    country: str | None = Field(
        default=None,
        max_length=100,
        description="Optional country filter (e.g., 'United States', 'Luxembourg').",
    )
    region_hq: Literal["Americas", "EMEA", "APAC"] | None = Field(
        default=None,
        description="Optional region HQ filter ('Americas', 'EMEA', or 'APAC').",
    )
    entity_type: Literal["Group", "Manager", "Fund", "ManCo"] | None = Field(
        default=None,
        description="Optional entity type filter ('Group', 'Manager', 'Fund', or 'ManCo').",
    )
    client_type: str | None = Field(
        default=None,
        max_length=100,
        description="Optional client type filter (e.g., 'Asset & Wealth Managers').",
    )


def build_tool_registry(repo: EntityRepository) -> dict[str, BaseTool]:
    """Create the complete registry of typed Python tools bound to the repository."""

    def _resolve_entity(entity_query: str) -> str:
        result = repo.resolve_entity(entity_query)
        return json.dumps(result.model_dump(), ensure_ascii=False)

    def _get_closest_parent(entity_query: str) -> str:
        result = repo.get_closest_parent(entity_query)
        return json.dumps(result.model_dump(), ensure_ascii=False)

    def _get_ownership_chain(entity_query: str) -> str:
        result = repo.get_ownership_chain(entity_query)
        return json.dumps(result.model_dump(), ensure_ascii=False)

    def _search_entities(
        country: str | None = None,
        region_hq: str | None = None,
        entity_type: str | None = None,
        client_type: str | None = None,
    ) -> str:
        result = repo.search_entities(
            country=country,
            region_hq=region_hq,
            entity_type=entity_type,
            client_type=client_type,
        )
        return json.dumps(result.model_dump(), ensure_ascii=False)

    tools: list[BaseTool] = [
        StructuredTool.from_function(
            func=_resolve_entity,
            name="resolve_entity",
            description=(
                "Resolve a legal entity name, partial name, or entity_id against the "
                "reference registry. Returns exact, fuzzy, ambiguous, or not_found status "
                "along with verified entity metadata."
            ),
            args_schema=EntityQueryInput,
        ),
        StructuredTool.from_function(
            func=_get_closest_parent,
            name="get_closest_parent",
            description=(
                "Find the immediate (closest) parent company legal name for an entity "
                "using the registry's parent_id relationship. Also handles fuzzy matches, "
                "root entities with no parent, ambiguous queries, and unknown entities."
            ),
            args_schema=EntityQueryInput,
        ),
        StructuredTool.from_function(
            func=_get_ownership_chain,
            name="get_ownership_chain",
            description=(
                "Trace the full ownership chain from an entity up to its ultimate parent "
                "company and list its direct subsidiaries."
            ),
            args_schema=EntityQueryInput,
        ),
        StructuredTool.from_function(
            func=_search_entities,
            name="search_entities",
            description=(
                "List or filter entities in the reference registry by country, region_hq, "
                "entity_type, or client_type. Call with no arguments to list all entities."
            ),
            args_schema=EntitySearchInput,
        ),
    ]
    return {tool.name: tool for tool in tools}


def select_allowed_tools(
    tool_registry: dict[str, BaseTool],
    allowed_tool_names: tuple[str, ...],
) -> list[BaseTool]:
    """Return ONLY the tools explicitly whitelisted by the chosen Markdown skill."""
    selected: list[BaseTool] = []
    for name in allowed_tool_names:
        if name not in tool_registry:
            raise ValueError(f"Skill references unknown tool '{name}'.")
        selected.append(tool_registry[name])
    return selected
