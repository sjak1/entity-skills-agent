"""SQLite database initialization, seeding, and connection helpers.

Uses SQLite for zero-infrastructure PoC execution while keeping all SQL
strictly parameterized behind a repository abstraction so swapping to
PostgreSQL / Amazon RDS in production requires only replacing the driver.
"""

from __future__ import annotations

import csv
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS entities (
    entity_id TEXT PRIMARY KEY,
    legal_name TEXT NOT NULL,
    country TEXT NOT NULL,
    region_hq TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    parent_id TEXT,
    ultimate_parent_id TEXT,
    client_type TEXT NOT NULL,
    FOREIGN KEY (parent_id) REFERENCES entities(entity_id)
);

CREATE INDEX IF NOT EXISTS idx_entities_legal_name ON entities(legal_name);
CREATE INDEX IF NOT EXISTS idx_entities_parent_id ON entities(parent_id);
CREATE INDEX IF NOT EXISTS idx_entities_region_type ON entities(region_hq, entity_type);

CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    query TEXT NOT NULL,
    status TEXT NOT NULL,
    skill_name TEXT,
    routing_confidence REAL,
    fallback_used INTEGER NOT NULL DEFAULT 0,
    total_latency_ms REAL NOT NULL DEFAULT 0.0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    guardrails_json TEXT NOT NULL DEFAULT '[]',
    answer TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_logs_timestamp ON audit_logs(timestamp DESC);
"""


def _clean_nullable(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


class DatabaseManager:
    """Manages SQLite connections, schema creation, and deterministic CSV seeding."""

    def __init__(self, db_path: Path, csv_path: Path) -> None:
        self.db_path = db_path
        self.csv_path = csv_path

    def initialize(self) -> int:
        """Create tables if needed and idempotently seed entity records from CSV."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            self._migrate_audit_columns(conn)
            return self._seed_entities(conn)

    @staticmethod
    def _migrate_audit_columns(conn: sqlite3.Connection) -> None:
        """Safely add token/cost columns to existing SQLite databases."""
        existing = {row["name"] for row in conn.execute("PRAGMA table_info(audit_logs)").fetchall()}
        migrations = (
            ("input_tokens", "INTEGER NOT NULL DEFAULT 0"),
            ("output_tokens", "INTEGER NOT NULL DEFAULT 0"),
            ("estimated_cost_usd", "REAL NOT NULL DEFAULT 0.0"),
        )
        for col_name, col_def in migrations:
            if col_name not in existing:
                conn.execute(f"ALTER TABLE audit_logs ADD COLUMN {col_name} {col_def}")
        conn.commit()

    def _seed_entities(self, conn: sqlite3.Connection) -> int:
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Entity seed CSV not found: {self.csv_path}")

        rows: list[tuple[str, str, str, str, str, str | None, str | None, str]] = []
        with self.csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                rows.append(
                    (
                        row["entity_id"].strip(),
                        row["legal_name"].strip(),
                        row["country"].strip(),
                        row["region_hq"].strip(),
                        row["entity_type"].strip(),
                        _clean_nullable(row.get("parent_id")),
                        _clean_nullable(row.get("ultimate_parent_id")),
                        row["client_type"].strip(),
                    )
                )

        # Upsert ensures deterministic sync with versioned CSV while preserving audit logs.
        # Disable FK checks briefly during upsert so parent/child ordering in CSV never fails.
        conn.execute("PRAGMA foreign_keys = OFF;")
        conn.executemany(
            """
            INSERT INTO entities (
                entity_id, legal_name, country, region_hq, entity_type,
                parent_id, ultimate_parent_id, client_type
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(entity_id) DO UPDATE SET
                legal_name = excluded.legal_name,
                country = excluded.country,
                region_hq = excluded.region_hq,
                entity_type = excluded.entity_type,
                parent_id = excluded.parent_id,
                ultimate_parent_id = excluded.ultimate_parent_id,
                client_type = excluded.client_type
            """,
            rows,
        )
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.commit()
        return len(rows)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection configured with Row factory and FK enforcement."""
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
        finally:
            conn.close()

    def health_check(self) -> bool:
        """Verify DB connectivity and that the entities table is populated."""
        try:
            with self.connect() as conn:
                row = conn.execute("SELECT COUNT(*) AS cnt FROM entities").fetchone()
                return bool(row and row["cnt"] > 0)
        except sqlite3.Error:
            return False
