"""Unit tests for Markdown skill loading, frontmatter validation, and criteria parsing."""

from __future__ import annotations

import pytest

from app.config import PROJECT_ROOT
from app.skills.loader import SkillRegistry, parse_skill_markdown


def test_registry_loads_all_three_markdown_skills() -> None:
    registry = SkillRegistry(PROJECT_ROOT / "skills")
    loaded = registry.load_all()

    assert set(loaded.keys()) == {"closest_parent", "entity_hierarchy", "entity_profile"}

    cp = loaded["closest_parent"]
    assert cp.allowed_tools == ("get_closest_parent", "resolve_entity")
    assert len(cp.acceptance_criteria) >= 5
    assert "get_closest_parent" in cp.acceptance_criteria[0]

    eh = loaded["entity_hierarchy"]
    assert "get_ownership_chain" in eh.allowed_tools
    assert len(eh.acceptance_criteria) >= 4

    ep = loaded["entity_profile"]
    assert "search_entities" in ep.allowed_tools
    assert len(ep.acceptance_criteria) >= 3


def test_router_catalog_uses_progressive_disclosure() -> None:
    registry = SkillRegistry(PROJECT_ROOT / "skills")
    registry.load_all()
    catalog = registry.render_router_catalog()

    assert "closest_parent" in catalog
    assert "entity_hierarchy" in catalog
    assert "entity_profile" in catalog
    # Full skill body sections should NOT bloat the router prompt
    assert "## Acceptance Criteria" not in catalog


def test_parse_skill_rejects_missing_frontmatter() -> None:
    with pytest.raises(ValueError, match="missing valid YAML frontmatter"):
        parse_skill_markdown("# No frontmatter here", source_file="bad.md")


def test_parse_skill_rejects_empty_allowed_tools() -> None:
    raw = """---
name: broken_skill
description: Missing allowed tools
allowed_tools: []
---
# Broken
"""
    with pytest.raises(ValueError, match="must declare at least one allowed tool"):
        parse_skill_markdown(raw, source_file="broken.md")
