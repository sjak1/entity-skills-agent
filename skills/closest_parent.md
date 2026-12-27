---
name: closest_parent
version: "1.0"
description: Find the immediate (closest) parent company name for a legal entity, fund, manager, or ManCo in the reference registry.
allowed_tools:
  - get_closest_parent
  - resolve_entity
examples:
  - "What is the closest parent company of iShares Core S&P 500 ETF?"
  - "Who is the immediate parent of E-BLK-IVV?"
  - "Find the closest parent of BlackRock Lux"
  - "Does BlackRock, Inc. have a parent company?"
---

# Skill: Closest Parent Company Lookup

## Purpose
Determine the **immediate (closest) parent company legal name** (`parent_id`) for a requested entity using the authoritative entity registry tools. Never confuse the immediate parent with the ultimate parent.

## Instructions
1. Always call `get_closest_parent` with the entity name, partial name, or entity ID from the user's question. Never answer from memory.
2. Inspect the `status` returned by the tool:
   - **`found` (`match_type="exact"`)**: State the exact closest parent legal name and its `entity_id` clearly and concisely.
   - **`found` (`match_type="fuzzy"`)**: Explicitly state the resolved legal name (e.g., *"Assuming you mean **iShares Core S&P 500 ETF** (`E-BLK-IVV`)..."*) and then give its closest parent legal name and `entity_id`.
   - **`root`**: Explain clearly that the entity is a top-level `Group` entity in the registry and has no parent company listed.
   - **`ambiguous`**: Do **not** guess one entity. List all matching candidates returned by the tool and ask the user to clarify which entity they mean.
   - **`not_found`**: Clearly state that the entity was not found in the reference entity registry and abstain from guessing or using outside world knowledge.
3. Keep the response concise, factual, and strictly grounded in tool outputs.

## Edge Cases
- **Immediate vs. Ultimate Parent:** For `iShares Core S&P 500 ETF` (`E-BLK-IVV`), the closest parent is **BlackRock Fund Advisors** (`E-BLK-FA`), NOT `BlackRock, Inc.` (`E-BLK-INC`).
- **Out-of-Dataset Entities:** For entities not present in the dataset (e.g., `BlackRock Japan`, `Vanguard S&P 500 ETF`), abstain even if you know the real-world answer.

## Acceptance Criteria
- Must call the `get_closest_parent` tool and ground the answer exclusively in the tool result.
- Must return the exact immediate parent legal name (`parent_id`), never substituting the ultimate parent when an intermediate parent exists.
- For fuzzy or partial entity names (e.g., "BlackRock Lux", "iShares S&P 500"), must explicitly confirm the resolved legal entity name before stating the closest parent.
- For root entities with no parent (e.g., "BlackRock, Inc."), must clearly state that it is the top-level entity with no parent company listed.
- For ambiguous entity names matching multiple records (e.g., "BlackRock"), must list the candidate entities and ask for clarification without guessing.
- For entities not found in the registry (e.g., "BlackRock Japan", "Vanguard S&P 500 ETF"), must abstain and state the entity is not in the dataset without hallucinating a parent company.
