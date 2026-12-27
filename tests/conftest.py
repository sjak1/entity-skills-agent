"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.config import PROJECT_ROOT, Settings
from app.data.database import DatabaseManager
from app.data.repository import EntityRepository
from app.llm.factory import MockEntityChatModel


@pytest.fixture()
def tmp_db_manager(tmp_path: Path) -> DatabaseManager:
    db = DatabaseManager(
        db_path=tmp_path / "test_entities.db",
        csv_path=PROJECT_ROOT / "data" / "entities.csv",
    )
    db.initialize()
    return db


@pytest.fixture()
def repo(tmp_db_manager: DatabaseManager) -> EntityRepository:
    return EntityRepository(tmp_db_manager)


@pytest.fixture()
def make_client(tmp_path: Path):
    """Factory returning a FastAPI TestClient wired with isolated SQLite DB & custom MockLLM."""

    def _factory(
        *,
        llm_mode: str = "normal",
        rate_limit_per_minute: int = 100,
        api_key: str | None = None,
    ) -> TestClient:
        settings = Settings(
            llm_provider="mock",
            database_path=str(
                tmp_path / f"api_{llm_mode}_{rate_limit_per_minute}_{bool(api_key)}.db"
            ),
            entities_csv_path=str(PROJECT_ROOT / "data" / "entities.csv"),
            skills_dir=str(PROJECT_ROOT / "skills"),
            rate_limit_per_minute=rate_limit_per_minute,
            api_key=api_key,
        )
        mock_llm = MockEntityChatModel(mode=llm_mode)  # type: ignore[arg-type]
        app = create_app(
            settings=settings,
            llm_override=mock_llm,
            model_id_override=f"mock-{llm_mode}",
        )
        return TestClient(app)

    return _factory
