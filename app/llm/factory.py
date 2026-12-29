"""LLM Provider Factory for AWS Bedrock (Mantle SigV4 & Converse), OpenAI, and MockLLM.

Production paths:
    - `bedrock_mantle`: ChatOpenAI signed with AWS SigV4 against Bedrock Mantle
      (`https://bedrock-mantle.<region>.api.aws/v1`, model `openai.gpt-oss-120b`).
    - `bedrock`: ChatBedrockConverse (`langchain-aws`) with adaptive retries and
      optional native AWS Bedrock Guardrails config.
    - Both use the standard boto3 IAM / `aws login` credential chain (zero static keys).
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from app.config import Settings
from app.llm.mock import MockEntityChatModel


def extract_text_content(content: Any) -> str:
    """Safely extract plain text from LangChain/Bedrock message content.

    Strips reasoning blocks (`reasoning_content` / `thinking`) returned by
    OpenAI reasoning models on AWS Bedrock and returns clean user-facing text.
    """
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text" and item.get("text"):
                    parts.append(str(item["text"]))
                elif "text" in item and item.get("type") not in {"reasoning_content", "thinking"}:
                    parts.append(str(item["text"]))
        return "\n".join(p.strip() for p in parts if p.strip()).strip()
    return str(content).strip()


class BedrockMantleSigV4Auth:
    """httpx.Auth adapter signing requests to AWS Bedrock Mantle with AWS SigV4."""

    def __init__(self, profile_name: str | None, region: str) -> None:
        import boto3

        self.session = boto3.Session(profile_name=profile_name, region_name=region)
        self.region = region

    def sync_auth_flow(self, request: Any):
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        creds = self.session.get_credentials()
        if creds is None:
            raise RuntimeError("No AWS credentials found for Bedrock Mantle SigV4 signing.")
        frozen = creds.get_frozen_credentials()
        request.read()
        headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in ("authorization", "x-amz-date", "x-amz-security-token", "host")
        }
        aws_req = AWSRequest(
            method=request.method,
            url=str(request.url),
            data=request.content,
            headers=headers,
        )
        SigV4Auth(frozen, "bedrock-mantle", self.region).add_auth(aws_req)
        for k, v in aws_req.headers.items():
            request.headers[k] = v
        yield request


def build_bedrock_mantle_chat_model(
    *,
    model_id: str,
    region: str,
    profile_name: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> BaseChatModel:
    """Create a ChatOpenAI instance signed with AWS SigV4 against Bedrock Mantle."""
    import httpx
    from langchain_openai import ChatOpenAI

    class _HttpxSigV4Auth(httpx.Auth):
        def __init__(self, signer: BedrockMantleSigV4Auth) -> None:
            self._signer = signer

        def sync_auth_flow(self, request: httpx.Request):
            yield from self._signer.sync_auth_flow(request)

    signer = BedrockMantleSigV4Auth(profile_name=profile_name, region=region)
    http_client = httpx.Client(auth=_HttpxSigV4Auth(signer), timeout=45.0)
    return ChatOpenAI(
        model=model_id,
        base_url=f"https://bedrock-mantle.{region}.api.aws/v1",
        api_key="aws-sigv4-signed",
        http_client=http_client,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def build_chat_model(settings: Settings) -> tuple[BaseChatModel, str]:
    """Instantiate the configured LangChain chat model and return (model, model_id)."""
    provider = settings.llm_provider

    if provider == "mock":
        return MockEntityChatModel(), "mock-entity-llm-v1"

    if provider == "bedrock_mantle":
        return (
            build_bedrock_mantle_chat_model(
                model_id=settings.bedrock_model_id,
                region=settings.aws_region,
                profile_name=settings.aws_profile,
                temperature=settings.bedrock_temperature,
                max_tokens=settings.bedrock_max_tokens,
            ),
            settings.bedrock_model_id,
        )

    if provider == "bedrock":
        from botocore.config import Config
        from langchain_aws import ChatBedrockConverse

        kwargs: dict[str, Any] = {
            "model": settings.bedrock_model_id,
            "region_name": settings.aws_region,
            "temperature": settings.bedrock_temperature,
            "max_tokens": settings.bedrock_max_tokens,
            "config": Config(retries={"max_attempts": 6, "mode": "adaptive"}),
        }
        if settings.aws_profile:
            kwargs["credentials_profile_name"] = settings.aws_profile
        if settings.bedrock_guardrail_id and settings.bedrock_guardrail_version:
            kwargs["guardrail_config"] = {
                "guardrailIdentifier": settings.bedrock_guardrail_id,
                "guardrailVersion": settings.bedrock_guardrail_version,
            }
        return ChatBedrockConverse(**kwargs), settings.bedrock_model_id

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return (
            ChatOpenAI(
                model=settings.openai_model,
                api_key=settings.openai_api_key,
                temperature=0.0,
            ),
            settings.openai_model,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")


__all__ = [
    "BedrockMantleSigV4Auth",
    "MockEntityChatModel",
    "build_bedrock_mantle_chat_model",
    "build_chat_model",
    "extract_text_content",
]
