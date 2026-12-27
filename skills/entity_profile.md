---
name: entity_profile
version: "1.0"
description: Retrieve entity profile metadata (country, region HQ, entity type, client type) or filter/list entities in the registry by jurisdiction or type.
allowed_tools:
  - resolve_entity
  - search_entities
examples:
  - "Which entities are headquartered in EMEA?"
  - "Give me the profile of BlackRock (Luxembourg) S.A."
  - "List all Fund entities in the dataset"
  - "What entity type and country is E-BLK-FA?"
---

# Skill: Entity Profile & Registry Filtering

## Purpose
Answer metadata questions about a specific entity (country, region HQ, entity type, client type) or filter the entity registry by country, region HQ, entity type, or client type.

## Instructions
1. For a specific entity's details, call `resolve_entity`.
2. For filtering or listing entities (e.g., all EMEA entities, all Funds, all entities in Luxembourg, or listing the full registry), call `search_entities` with the relevant filter parameters.
3. Inspect the tool response:
   - **`exact` / `fuzzy` / `found`**: Present only the verified fields returned by the tool (`entity_id`, `legal_name`, `country`, `region_hq`, `entity_type`, `client_type`). For fuzzy matches, confirm the resolved legal name first.
   - **`ambiguous`**: List the candidate entities and ask for clarification.
   - **`not_found`**: Clearly state that no matching entity was found in the registry.

## Acceptance Criteria
- Must invoke `resolve_entity` or `search_entities` and report only verified metadata from tool outputs.
- Must accurately report entity attributes (`entity_id`, `legal_name`, `country`, `region_hq`, `entity_type`, `client_type`) with zero fabricated fields.
- For filtered registry queries (e.g., EMEA entities, Fund entities), must list every matching record and no non-matching records.
- Must abstain cleanly when no matching entity exists in the registry.
