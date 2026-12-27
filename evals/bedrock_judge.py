"""Custom DeepEvalBaseLLM wrapper routing GEval judging through AWS Bedrock (OpenAI models).

By default DeepEval sends LLM-as-a-judge calls directly to OpenAI. This wrapper lets
the entire stack — both the LangChain agent AND DeepEval's GEval judge — run on AWS
Bedrock using standard IAM credentials with zero direct OpenAI API key dependency.
"""

from __future__ import annotations

import json
import re
from typing import Any

from deepeval.models import DeepEvalBaseLLM
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from app.config import Settings
from app.llm.factory import extract_text_content

JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _parse_schema_response(raw_text: str, schema: type[BaseModel]) -> BaseModel:
    """Parse raw LLM JSON text into a Pydantic schema required by DeepEval."""
    fenced = JSON_FENCE_RE.search(raw_text)
    candidate = fenced.group(1) if fenced else raw_text.strip()
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = candidate[start : end + 1]
    data = json.loads(candidate)
    return schema.model_validate(data)


class BedrockDeepEvalLLM(DeepEvalBaseLLM):
    """DeepEval Judge LLM backed by LangChain ChatBedrockConverse / Bedrock Mantle."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model_id = settings.eval_judge_model_id
        self.input_tokens = 0
        self.output_tokens = 0
        self._model = self.load_model()

    def _record_usage(self, msg: Any) -> None:
        usage = getattr(msg, "usage_metadata", None)
        if isinstance(usage, dict):
            self.input_tokens += int(usage.get("input_tokens", 0) or 0)
            self.output_tokens += int(usage.get("output_tokens", 0) or 0)

    def load_model(self) -> Any:
        if self.settings.eval_judge_provider == "bedrock_mantle":
            from app.llm.factory import build_bedrock_mantle_chat_model

            return build_bedrock_mantle_chat_model(
                model_id=self.model_id,
                region=self.settings.aws_region,
                profile_name=self.settings.aws_profile,
                temperature=0.0,
                max_tokens=1024,
            )

        from botocore.config import Config
        from langchain_aws import ChatBedrockConverse

        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "region_name": self.settings.aws_region,
            "temperature": 0.0,
            "max_tokens": 1024,
            "config": Config(retries={"max_attempts": 6, "mode": "adaptive"}),
        }
        if self.settings.aws_profile:
            kwargs["credentials_profile_name"] = self.settings.aws_profile
        return ChatBedrockConverse(**kwargs)

    def get_model_name(self) -> str:
        return f"{self.settings.eval_judge_provider}/{self.model_id}"

    def generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
        if schema is not None:
            try:
                try:
                    structured = self._model.with_structured_output(
                        schema, method="function_calling", include_raw=True
                    )
                except TypeError:
                    structured = self._model.with_structured_output(schema, include_raw=True)
                payload = structured.invoke([HumanMessage(content=prompt)])
                if isinstance(payload, dict) and "raw" in payload:
                    self._record_usage(payload["raw"])
                    parsed = payload.get("parsed")
                    if isinstance(parsed, schema):
                        return parsed
                    if isinstance(parsed, dict):
                        return schema.model_validate(parsed)
                elif isinstance(payload, schema):
                    return payload
            except Exception:
                # Fallback to explicit JSON extraction if Bedrock model refuses tool-schema mode
                pass

            raw_msg = self._model.invoke([HumanMessage(content=prompt)])
            self._record_usage(raw_msg)
            return _parse_schema_response(extract_text_content(raw_msg.content), schema)

        msg = self._model.invoke([HumanMessage(content=prompt)])
        self._record_usage(msg)
        return extract_text_content(msg.content)

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
        return self.generate(prompt, schema=schema)
