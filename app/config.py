"""Centralized Pydantic configuration for the Entity Skills Agent."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM provider
    llm_provider: Literal["bedrock_mantle", "bedrock", "openai", "mock"] = Field(
        default="mock",
        description=(
            "Active LLM backend: 'bedrock_mantle' (Bedrock OpenAI-compatible SigV4 endpoint), "
            "'bedrock' (ChatBedrockConverse), 'openai', or 'mock' (offline/tests)."
        ),
    )

    # AWS Bedrock (OpenAI models via Bedrock Mantle or Converse API)
    aws_region: str = Field(default="us-east-1")
    aws_profile: str | None = Field(default=None)
    bedrock_model_id: str = Field(default="openai.gpt-oss-120b")
    bedrock_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    bedrock_max_tokens: int = Field(default=1024, ge=64, le=8192)
    bedrock_guardrail_id: str | None = Field(default=None)
    bedrock_guardrail_version: str | None = Field(default=None)

    # Optional direct OpenAI fallback
    openai_api_key: str | None = Field(default=None)
    openai_model: str = Field(default="gpt-4o-mini")

    # DeepEval judge configuration
    eval_judge_provider: Literal["bedrock_mantle", "bedrock", "openai"] = Field(
        default="bedrock_mantle"
    )
    eval_judge_model_id: str = Field(default="openai.gpt-oss-120b")

    # Paths
    database_path: str = Field(default="data/entities.db")
    entities_csv_path: str = Field(default="data/entities.csv")
    skills_dir: str = Field(default="skills")
    eval_report_path: str = Field(default="evals/latest_report.json")

    # Guardrail & runtime limits
    max_input_chars: int = Field(default=2000, ge=100, le=20000)
    router_confidence_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    max_tool_calls: int = Field(default=4, ge=1, le=12)
    agent_timeout_seconds: int = Field(default=30, ge=5, le=120)
    rate_limit_per_minute: int = Field(default=60, ge=1, le=1000)

    # Observability, Auth & UI
    api_key: str | None = Field(
        default=None,
        description="Optional API key; when set, /api/v1/* endpoints require matching X-API-Key header.",
    )
    log_level: str = Field(default="INFO")
    api_base_url: str = Field(default="http://localhost:8000")

    def resolve_path(self, raw_path: str) -> Path:
        path = Path(raw_path)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def resolved_db_path(self) -> Path:
        return self.resolve_path(self.database_path)

    @property
    def resolved_csv_path(self) -> Path:
        return self.resolve_path(self.entities_csv_path)

    @property
    def resolved_skills_dir(self) -> Path:
        return self.resolve_path(self.skills_dir)

    @property
    def resolved_eval_report_path(self) -> Path:
        return self.resolve_path(self.eval_report_path)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
