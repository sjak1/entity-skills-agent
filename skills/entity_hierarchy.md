---
name: entity_hierarchy
version: "1.0"
description: Trace the full corporate ownership chain up to the ultimate parent company, or list direct subsidiaries under a parent entity.
allowed_tools:
  - get_ownership_chain
  - resolve_entity
examples:
  - "What is the ultimate parent of iShares Core S&P 500 ETF?"
  - "Show the full ownership hierarchy for E-BLK-IVV"
  - "Which entities are direct subsidiaries of BlackRock, Inc.?"
---

# Skill: Entity Hierarchy & Ultimate Parent Lookup

## Purpose
Trace the multi-level ownership chain from any entity up to its **ultimate parent company** (derived dynamically by traversing `parent_id` links), and identify direct subsidiaries when asked.

## Instructions
1. Always call `get_ownership_chain` with the entity name or ID from the user's question. Never rely on parametric memory.
2. Inspect the `status` returned by the tool:
   - **`found`**: Present the full ownership chain from the requested entity up to the ultimate parent, explicitly naming the **ultimate parent** legal name and `entity_id`. If `match_type="fuzzy"`, confirm the resolved entity name first.
   - **`root`**: Explain that the entity is already the ultimate parent (`Group`) and list its direct subsidiaries if returned by the tool.
   - **`ambiguous`**: List all matching candidate entities and ask the user to clarify.
   - **`not_found`**: Clearly state the entity is not in the reference registry and abstain.
3. Distinguish clearly between the immediate parent and the ultimate parent when the chain has 3 or more levels.

## Acceptance Criteria
- Must call `get_ownership_chain` and base the hierarchy strictly on the tool output.
- Must accurately identify the ultimate parent company derived from recursive parent traversal (e.g., `BlackRock, Inc.` for `iShares Core S&P 500 ETF`).
- When showing a multi-step hierarchy, must preserve the exact parent-child order without skipping intermediate entities.
- When asked about direct subsidiaries of a parent entity, must list only the exact direct children returned by the tool.
- Must abstain cleanly when an entity is not found in the registry and clarify when a query is ambiguous.
