"""Repository for entity lookup, hierarchy traversal, fuzzy resolution, and audit logs."""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from typing import Any

from rapidfuzz import fuzz

from app.data.database import DatabaseManager
from app.schemas import (
    ClosestParentResult,
    EntityRecord,
    EntityResolutionResult,
    EntitySearchResult,
    MetricsSummary,
    OwnershipChainResult,
    ResolutionCandidate,
)

# Generic corporate/filler words ignored when checking whether every meaningful
# qualifier in a user query aligns with a candidate entity.
STOP_TOKENS = frozenset(
    {
        "inc",
        "sa",
        "s",
        "a",
        "ltd",
        "llc",
        "lp",
        "plc",
        "corp",
        "corporation",
        "co",
        "company",
        "the",
        "of",
        "and",
        "for",
    }
)

TOKEN_FUZZ_THRESHOLD = 78.0
MAX_HIERARCHY_DEPTH = 15


def _normalize_text(text: str) -> str:
    """Lowercase, normalize S&P-style tokens, and strip punctuation."""
    cleaned = text.lower().strip()
    cleaned = cleaned.replace("&", "")
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _meaningful_tokens(text: str) -> list[str]:
    tokens = _normalize_text(text).split()
    meaningful = [tok for tok in tokens if tok not in STOP_TOKENS]
    return meaningful if meaningful else tokens


def _row_to_entity(row: sqlite3.Row) -> EntityRecord:
    return EntityRecord(
        entity_id=row["entity_id"],
        legal_name=row["legal_name"],
        country=row["country"],
        region_hq=row["region_hq"],
        entity_type=row["entity_type"],
        parent_id=row["parent_id"],
        ultimate_parent_id=row["ultimate_parent_id"],
        client_type=row["client_type"],
    )


class EntityRepository:
    """Deterministic, parameterized SQL repository for entity hierarchy queries."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def list_all(self) -> list[EntityRecord]:
        with self.db.connect() as conn:
            rows = conn.execute("SELECT * FROM entities ORDER BY entity_id ASC").fetchall()
            return [_row_to_entity(r) for r in rows]

    def get_by_id(self, entity_id: str) -> EntityRecord | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM entities WHERE UPPER(entity_id) = UPPER(?)",
                (entity_id.strip(),),
            ).fetchone()
            return _row_to_entity(row) if row else None

    def resolve_entity(self, query: str) -> EntityResolutionResult:
        """Resolve an entity by exact ID/name or token-verified fuzzy matching.

        Key anti-hallucination invariant:
        Every meaningful token in the query must align (exact, prefix >= 3 chars,
        or RapidFuzz ratio >= 78) with a token in the candidate's legal name or ID.
        This prevents false positives like matching 'BlackRock Japan' -> 'BlackRock, Inc.'
        or 'Vanguard S&P 500 ETF' -> 'iShares Core S&P 500 ETF'.
        """
        raw_query = query.strip()
        if not raw_query:
            return EntityResolutionResult(
                status="not_found",
                query=raw_query,
                message="Empty entity query provided.",
            )

        entities = self.list_all()
        norm_query = _normalize_text(raw_query)

        # 1. Exact entity_id match
        for ent in entities:
            if ent.entity_id.lower() == raw_query.lower():
                return EntityResolutionResult(
                    status="exact",
                    query=raw_query,
                    matched_entity=ent,
                    confidence=1.0,
                    candidates=[
                        ResolutionCandidate(
                            entity_id=ent.entity_id,
                            legal_name=ent.legal_name,
                            entity_type=ent.entity_type,
                            country=ent.country,
                            score=1.0,
                        )
                    ],
                    message=f"Exact entity_id match: {ent.legal_name} ({ent.entity_id}).",
                )

        # 2. Exact normalized legal_name match (e.g., "BlackRock, Inc." or "BlackRock Inc")
        for ent in entities:
            if _normalize_text(ent.legal_name) == norm_query:
                return EntityResolutionResult(
                    status="exact",
                    query=raw_query,
                    matched_entity=ent,
                    confidence=1.0,
                    candidates=[
                        ResolutionCandidate(
                            entity_id=ent.entity_id,
                            legal_name=ent.legal_name,
                            entity_type=ent.entity_type,
                            country=ent.country,
                            score=1.0,
                        )
                    ],
                    message=f"Exact legal_name match: {ent.legal_name} ({ent.entity_id}).",
                )

        # 3. Exact short-code / ticker suffix match on entity_id (e.g., "IVV" -> "E-BLK-IVV")
        # Only match the final segment of entity_id if it's >= 2 chars and unique.
        if " " not in norm_query and len(norm_query) >= 2:
            suffix_matches = [
                ent
                for ent in entities
                if ent.entity_id.lower().split("-")[-1] == norm_query
                and norm_query not in {"inc"}  # avoid "inc" alone matching E-BLK-INC
            ]
            if len(suffix_matches) == 1:
                ent = suffix_matches[0]
                return EntityResolutionResult(
                    status="fuzzy",
                    query=raw_query,
                    matched_entity=ent,
                    confidence=0.92,
                    candidates=[
                        ResolutionCandidate(
                            entity_id=ent.entity_id,
                            legal_name=ent.legal_name,
                            entity_type=ent.entity_type,
                            country=ent.country,
                            score=0.92,
                        )
                    ],
                    message=(
                        f"Resolved short code '{raw_query}' to {ent.legal_name} ({ent.entity_id})."
                    ),
                )

        # 4. Token-aligned fuzzy matching
        query_tokens = _meaningful_tokens(raw_query)
        if not query_tokens:
            return EntityResolutionResult(
                status="not_found",
                query=raw_query,
                message=f"No entity found matching '{raw_query}'.",
            )

        scored: list[tuple[EntityRecord, float]] = []
        for ent in entities:
            cand_tokens = _meaningful_tokens(ent.legal_name)
            id_tokens = [seg for seg in ent.entity_id.lower().split("-") if len(seg) >= 2]
            all_cand_tokens = cand_tokens + id_tokens

            token_scores: list[float] = []
            all_aligned = True
            for q_tok in query_tokens:
                best_tok_score = 0.0
                for c_tok in all_cand_tokens:
                    if q_tok == c_tok:
                        best_tok_score = 100.0
                        break
                    # Prefix match (e.g., "lux" -> "luxembourg")
                    if len(q_tok) >= 3 and c_tok.startswith(q_tok):
                        best_tok_score = max(best_tok_score, 90.0)
                    else:
                        best_tok_score = max(best_tok_score, float(fuzz.ratio(q_tok, c_tok)))
                if best_tok_score < TOKEN_FUZZ_THRESHOLD:
                    all_aligned = False
                    break
                token_scores.append(best_tok_score)

            if not all_aligned:
                continue

            avg_token_score = sum(token_scores) / len(token_scores)
            # Combine token alignment precision with overall string similarity so more
            # specific matches rank higher, while equal coverage ties stay ambiguous.
            overall_sim = float(fuzz.token_set_ratio(norm_query, _normalize_text(ent.legal_name)))
            combined = round(((0.65 * avg_token_score) + (0.35 * overall_sim)) / 100.0, 4)
            scored.append((ent, min(combined, 0.99)))

        if not scored:
            return EntityResolutionResult(
                status="not_found",
                query=raw_query,
                confidence=0.0,
                candidates=[],
                message=f"No entity matching '{raw_query}' was found in the entity registry.",
            )

        scored.sort(key=lambda pair: pair[1], reverse=True)
        candidates = [
            ResolutionCandidate(
                entity_id=ent.entity_id,
                legal_name=ent.legal_name,
                entity_type=ent.entity_type,
                country=ent.country,
                score=score,
            )
            for ent, score in scored
        ]

        # If multiple candidates satisfy 100% meaningful-token alignment (e.g., "BlackRock"
        # matches 3 BlackRock entities), treat as ambiguous rather than guessing.
        if len(scored) > 1:
            top_score = scored[0][1]
            second_score = scored[1][1]
            if (top_score - second_score) < 0.08:
                names = ", ".join(f"{c.legal_name} ({c.entity_id})" for c in candidates)
                return EntityResolutionResult(
                    status="ambiguous",
                    query=raw_query,
                    confidence=top_score,
                    candidates=candidates,
                    message=(
                        f"Query '{raw_query}' is ambiguous and matches multiple entities: {names}."
                    ),
                )

        best_entity, best_score = scored[0]
        return EntityResolutionResult(
            status="fuzzy",
            query=raw_query,
            matched_entity=best_entity,
            confidence=best_score,
            candidates=candidates,
            message=(
                f"Fuzzy-matched '{raw_query}' to {best_entity.legal_name} "
                f"({best_entity.entity_id}) with confidence {best_score:.2f}."
            ),
        )

    def get_closest_parent(self, entity_query: str) -> ClosestParentResult:
        """Find the immediate (closest) parent company via parameterized SQL self-join."""
        resolution = self.resolve_entity(entity_query)

        if resolution.status == "not_found":
            return ClosestParentResult(
                status="not_found",
                query=entity_query,
                match_type="none",
                message=resolution.message,
            )

        if resolution.status == "ambiguous":
            return ClosestParentResult(
                status="ambiguous",
                query=entity_query,
                match_type="none",
                match_confidence=resolution.confidence,
                candidates=resolution.candidates,
                message=resolution.message,
            )

        assert resolution.matched_entity is not None
        entity = resolution.matched_entity
        match_type: Any = resolution.status

        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT
                    p.entity_id, p.legal_name, p.country, p.region_hq,
                    p.entity_type, p.parent_id, p.ultimate_parent_id, p.client_type
                FROM entities c
                LEFT JOIN entities p ON c.parent_id = p.entity_id
                WHERE c.entity_id = ?
                """,
                (entity.entity_id,),
            ).fetchone()

        if row is None or row["entity_id"] is None:
            return ClosestParentResult(
                status="root",
                query=entity_query,
                match_type=match_type,
                match_confidence=resolution.confidence,
                entity=entity,
                parent=None,
                candidates=resolution.candidates,
                message=(
                    f"{entity.legal_name} ({entity.entity_id}) is a top-level {entity.entity_type} "
                    f"entity and has no parent company listed in the registry."
                ),
            )

        parent = _row_to_entity(row)
        return ClosestParentResult(
            status="found",
            query=entity_query,
            match_type=match_type,
            match_confidence=resolution.confidence,
            entity=entity,
            parent=parent,
            candidates=resolution.candidates,
            message=(
                f"The closest parent company of {entity.legal_name} ({entity.entity_id}) "
                f"is {parent.legal_name} ({parent.entity_id})."
            ),
        )

    def get_ownership_chain(self, entity_query: str) -> OwnershipChainResult:
        """Traverse upward via cycle-safe SQLite recursive CTE to find the ultimate parent."""
        resolution = self.resolve_entity(entity_query)

        if resolution.status == "not_found":
            return OwnershipChainResult(
                status="not_found",
                query=entity_query,
                match_type="none",
                message=resolution.message,
            )

        if resolution.status == "ambiguous":
            return OwnershipChainResult(
                status="ambiguous",
                query=entity_query,
                match_type="none",
                candidates=resolution.candidates,
                message=resolution.message,
            )

        assert resolution.matched_entity is not None
        entity = resolution.matched_entity
        match_type: Any = resolution.status

        with self.db.connect() as conn:
            chain_rows = conn.execute(
                """
                WITH RECURSIVE hierarchy(
                    entity_id, legal_name, country, region_hq, entity_type,
                    parent_id, ultimate_parent_id, client_type, depth, path
                ) AS (
                    SELECT
                        entity_id, legal_name, country, region_hq, entity_type,
                        parent_id, ultimate_parent_id, client_type,
                        0 AS depth,
                        '|' || entity_id || '|' AS path
                    FROM entities
                    WHERE entity_id = ?
                    UNION ALL
                    SELECT
                        p.entity_id, p.legal_name, p.country, p.region_hq, p.entity_type,
                        p.parent_id, p.ultimate_parent_id, p.client_type,
                        h.depth + 1,
                        h.path || p.entity_id || '|'
                    FROM entities p
                    INNER JOIN hierarchy h ON h.parent_id = p.entity_id
                    WHERE h.depth < ?
                      AND INSTR(h.path, '|' || p.entity_id || '|') = 0
                )
                SELECT
                    entity_id, legal_name, country, region_hq, entity_type,
                    parent_id, ultimate_parent_id, client_type
                FROM hierarchy
                ORDER BY depth ASC
                """,
                (entity.entity_id, MAX_HIERARCHY_DEPTH),
            ).fetchall()

            child_rows = conn.execute(
                """
                SELECT * FROM entities
                WHERE parent_id = ?
                ORDER BY entity_id ASC
                """,
                (entity.entity_id,),
            ).fetchall()

        chain = [_row_to_entity(r) for r in chain_rows]
        direct_children = [_row_to_entity(r) for r in child_rows]
        ultimate_parent = chain[-1] if len(chain) > 1 else None

        if ultimate_parent is None:
            return OwnershipChainResult(
                status="root",
                query=entity_query,
                match_type=match_type,
                entity=entity,
                chain=chain,
                ultimate_parent=entity,
                direct_children=direct_children,
                candidates=resolution.candidates,
                message=(
                    f"{entity.legal_name} ({entity.entity_id}) is already the ultimate parent "
                    f"({entity.entity_type}) with {len(direct_children)} direct subsidiary/subsidiaries."
                ),
            )

        chain_text = " -> ".join(f"{e.legal_name} ({e.entity_id})" for e in chain)
        return OwnershipChainResult(
            status="found",
            query=entity_query,
            match_type=match_type,
            entity=entity,
            chain=chain,
            ultimate_parent=ultimate_parent,
            direct_children=direct_children,
            candidates=resolution.candidates,
            message=(
                f"Ownership chain: {chain_text}. "
                f"Ultimate parent: {ultimate_parent.legal_name} ({ultimate_parent.entity_id})."
            ),
        )

    def search_entities(
        self,
        *,
        country: str | None = None,
        region_hq: str | None = None,
        entity_type: str | None = None,
        client_type: str | None = None,
    ) -> EntitySearchResult:
        """Filter entities deterministically using parameterized SQL."""
        clauses: list[str] = []
        params: list[str] = []
        filters: dict[str, str] = {}

        for column, value in (
            ("country", country),
            ("region_hq", region_hq),
            ("entity_type", entity_type),
            ("client_type", client_type),
        ):
            if value and value.strip():
                cleaned = value.strip()
                filters[column] = cleaned
                clauses.append(f"LOWER({column}) = LOWER(?)")
                params.append(cleaned)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM entities {where_sql} ORDER BY entity_id ASC"

        with self.db.connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        entities = [_row_to_entity(r) for r in rows]
        if not entities:
            return EntitySearchResult(
                status="not_found",
                filters=filters,
                count=0,
                entities=[],
                message=f"No entities found matching filters: {filters}.",
            )

        return EntitySearchResult(
            status="found",
            filters=filters,
            count=len(entities),
            entities=entities,
            message=f"Found {len(entities)} entity record(s) matching filters.",
        )

    # ------------------------------------------------------------------
    # Audit & Telemetry Persistence (powers GET /api/v1/metrics + Streamlit)
    # ------------------------------------------------------------------

    def record_audit_log(
        self,
        *,
        request_id: str,
        timestamp: str,
        query: str,
        status: str,
        skill_name: str | None,
        routing_confidence: float | None,
        fallback_used: bool,
        total_latency_ms: float,
        input_tokens: int = 0,
        output_tokens: int = 0,
        estimated_cost_usd: float = 0.0,
        tool_calls: list[dict[str, Any]],
        guardrails: list[dict[str, Any]],
        answer: str,
    ) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (
                    request_id, timestamp, query, status, skill_name,
                    routing_confidence, fallback_used, total_latency_ms,
                    input_tokens, output_tokens, estimated_cost_usd,
                    tool_calls_json, guardrails_json, answer
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    timestamp,
                    query,
                    status,
                    skill_name,
                    routing_confidence,
                    1 if fallback_used else 0,
                    round(total_latency_ms, 2),
                    int(input_tokens or 0),
                    int(output_tokens or 0),
                    round(float(estimated_cost_usd or 0.0), 6),
                    json.dumps(tool_calls, default=str),
                    json.dumps(guardrails, default=str),
                    answer,
                ),
            )
            conn.commit()

    def get_metrics_summary(self, recent_limit: int = 25) -> MetricsSummary:
        with self.db.connect() as conn:
            rows = conn.execute("SELECT * FROM audit_logs ORDER BY id DESC").fetchall()

        total = len(rows)
        blocked = sum(1 for r in rows if r["status"] == "blocked")
        out_of_scope = sum(1 for r in rows if r["status"] == "out_of_scope")
        fallbacks = sum(1 for r in rows if r["fallback_used"])
        avg_latency = (
            round(sum(float(r["total_latency_ms"]) for r in rows) / total, 2) if total else 0.0
        )
        total_in_tokens = sum(int(r["input_tokens"] or 0) for r in rows)
        total_out_tokens = sum(int(r["output_tokens"] or 0) for r in rows)
        total_cost = round(sum(float(r["estimated_cost_usd"] or 0.0) for r in rows), 6)

        skill_counts: Counter[str] = Counter()
        guardrail_counts: Counter[str] = Counter()
        for row in rows:
            skill_counts[row["skill_name"] or "blocked_at_input"] += 1
            for event in json.loads(row["guardrails_json"] or "[]"):
                if event.get("action") in {"block", "redact", "fallback"}:
                    key = f"{event.get('layer')}:{event.get('check')}:{event.get('action')}"
                    guardrail_counts[key] += 1

        recent = [
            {
                "request_id": r["request_id"],
                "timestamp": r["timestamp"],
                "query": r["query"],
                "status": r["status"],
                "skill_name": r["skill_name"],
                "routing_confidence": r["routing_confidence"],
                "fallback_used": bool(r["fallback_used"]),
                "total_latency_ms": r["total_latency_ms"],
                "input_tokens": int(r["input_tokens"] or 0),
                "output_tokens": int(r["output_tokens"] or 0),
                "estimated_cost_usd": float(r["estimated_cost_usd"] or 0.0),
                "tool_calls": json.loads(r["tool_calls_json"] or "[]"),
                "guardrails": json.loads(r["guardrails_json"] or "[]"),
                "answer": r["answer"],
            }
            for r in rows[:recent_limit]
        ]

        return MetricsSummary(
            total_requests=total,
            blocked_requests=blocked,
            out_of_scope_requests=out_of_scope,
            fallback_count=fallbacks,
            avg_latency_ms=avg_latency,
            total_input_tokens=total_in_tokens,
            total_output_tokens=total_out_tokens,
            total_estimated_cost_usd=total_cost,
            skill_distribution=dict(skill_counts),
            guardrail_triggers=dict(guardrail_counts),
            recent_requests=recent,
        )
