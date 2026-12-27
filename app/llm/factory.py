"""LLM Provider Factory supporting AWS Bedrock (OpenAI models), OpenAI, and MockLLM.

Production path:
    ChatBedrockConverse (langchain-aws) targeting AWS Bedrock's OpenAI models
    (e.g., `openai.gpt-oss-120b-1:0`) with standard boto3 IAM credential chain
    and optional native AWS Bedrock Guardrails config.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import Any, Literal

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool

from app.config import Settings
from app.schemas import RouteDecision


def extract_text_content(content: Any) -> str:
    """Safely extract plain text from LangChain/Bedrock message content.

    AWS Bedrock's OpenAI open-weight models (`openai.gpt-oss-*`) may return
    structured content blocks including `reasoning_content` alongside `text`.
    This strips reasoning blocks and returns clean user-facing text.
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


def _extract_entity_from_query(query: str) -> str:
    """Heuristic entity extraction used exclusively by MockEntityChatModel."""
    cleaned = query.strip().rstrip("?!.")

    # Direct entity_id pattern (e.g. E-BLK-IVV)
    id_match = re.search(r"\b(E-[A-Z0-9]+-[A-Z0-9]+)\b", cleaned, flags=re.IGNORECASE)
    if id_match:
        return id_match.group(1).upper()

    # Common phrasings: "... of <ENTITY>", "... for <ENTITY>", "about <ENTITY>"
    for pattern in (
        r"(?:closest|immediate|direct|ultimate)\s+parent(?:\s+company)?(?:\s+name)?\s+(?:of|for)\s+(.+)$",
        r"(?:ownership\s+(?:chain|hierarchy)|hierarchy|subsidiaries|children)\s+(?:of|for)\s+(.+)$",
        r"(?:profile|details|metadata|info|information)\s+(?:of|for|about|on)\s+(.+)$",
        r"(?:does|is)\s+(.+?)\s+(?:have\s+a\s+parent|a\s+subsidiary|owned\s+by)",
        r"(?:who\s+(?:ultimately\s+)?owns)\s+(.+)$",
        r"(?:what\s+entity\s+type(?:\s+and\s+country)?\s+is)\s+(.+)$",
        r"(?:parent\s+(?:company\s+)?(?:of|for))\s+(.+)$",
    ):
        match = re.search(pattern, cleaned, flags=re.IGNORECASE)
        if match:
            candidate = match.group(1).strip().strip("'\"`")
            candidate = re.sub(
                r"\s+(?:in\s+the\s+(?:dataset|registry|table))$", "", candidate, flags=re.IGNORECASE
            )
            if candidate:
                return candidate

    return cleaned


def _extract_filters_from_query(query: str) -> dict[str, str]:
    """Heuristic filter extraction used exclusively by MockEntityChatModel."""
    lower = query.lower()
    filters: dict[str, str] = {}
    if "emea" in lower:
        filters["region_hq"] = "EMEA"
    elif "americas" in lower:
        filters["region_hq"] = "Americas"

    if "luxembourg" in lower:
        filters["country"] = "Luxembourg"
    elif "united states" in lower or re.search(r"\bus\b|\busa\b", lower):
        filters["country"] = "United States"

    for etype in ("Fund", "Manager", "ManCo", "Group"):
        if re.search(rf"\b{etype.lower()}s?\b", lower):
            filters["entity_type"] = etype
            break

    return filters


class MockEntityChatModel(BaseChatModel):
    """Deterministic LangChain BaseChatModel for offline development and integration tests.

    Supports:
    - `with_structured_output(RouteDecision)` for Stage-1 routing
    - `bind_tools(tools)` for Stage-2 bounded tool execution
    - Configurable failure modes (`hallucinate`, `no_tool`, `unauthorized_tool`)
      to deterministically verify Layer 2 and Layer 3 guardrails in CI!
    """

    mode: Literal["normal", "hallucinate", "no_tool", "unauthorized_tool"] = "normal"
    bound_tool_names: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "mock-entity-chat"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, BaseMessage]:
        names: list[str] = []
        for t in tools:
            if isinstance(t, BaseTool):
                names.append(t.name)
            elif isinstance(t, dict) and "name" in t:
                names.append(str(t["name"]))
            elif hasattr(t, "__name__"):
                names.append(str(t.__name__))
        return MockEntityChatModel(mode=self.mode, bound_tool_names=names)

    def with_structured_output(
        self,
        schema: dict[str, Any] | type,
        **kwargs: Any,
    ) -> Runnable[Any, Any]:
        """Deterministic Stage-1 skill router returning RouteDecision."""

        def _route(messages_or_input: Any) -> RouteDecision:
            text = ""
            if isinstance(messages_or_input, list):
                for msg in reversed(messages_or_input):
                    if isinstance(msg, HumanMessage):
                        text = extract_text_content(msg.content)
                        break
            else:
                text = str(messages_or_input)

            lower = text.lower().strip()

            # Conversational greetings / help -> greeting (zero-tool onboarding)
            if re.fullmatch(
                r"(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|thanks|thank\s+you|help|what\s+can\s+you\s+do)[!.?]*",
                lower,
            ):
                return RouteDecision(
                    skill_name="greeting",
                    confidence=0.98,
                    reasoning="Simple conversational greeting or capability inquiry.",
                )

            # Out-of-scope keywords
            if any(
                kw in lower
                for kw in (
                    "poem",
                    "weather",
                    "stock price",
                    "recipe",
                    "joke",
                    "translate",
                    "write code",
                    "football",
                    "movie",
                )
            ):
                return RouteDecision(
                    skill_name="out_of_scope",
                    confidence=0.95,
                    reasoning="Query is outside entity reference data and ownership hierarchy scope.",
                )

            # Ultimate parent / full hierarchy / subsidiaries -> entity_hierarchy
            if any(
                kw in lower
                for kw in (
                    "ultimate parent",
                    "ownership chain",
                    "full hierarchy",
                    "hierarchy",
                    "subsidiaries",
                    "subsidiary",
                    "children",
                    "who ultimately owns",
                )
            ):
                return RouteDecision(
                    skill_name="entity_hierarchy",
                    confidence=0.94,
                    reasoning="Query asks for multi-level ownership chain, ultimate parent, or subsidiaries.",
                )

            # Metadata / profile / region / type listing -> entity_profile
            if any(
                kw in lower
                for kw in (
                    "profile",
                    "headquartered",
                    "emea",
                    "americas",
                    "entity type",
                    "client type",
                    "country",
                    "jurisdiction",
                    "list all",
                    "which entities",
                    "show all entities",
                )
            ):
                return RouteDecision(
                    skill_name="entity_profile",
                    confidence=0.92,
                    reasoning="Query asks for entity metadata, jurisdiction, or filtered registry listing.",
                )

            # Immediate / closest parent -> closest_parent
            if any(
                kw in lower
                for kw in (
                    "parent",
                    "owns",
                    "owner",
                    "e-blk-",
                    "ishares",
                    "blackrock",
                    "vanguard",
                    "ivv",
                )
            ):
                return RouteDecision(
                    skill_name="closest_parent",
                    confidence=0.95,
                    reasoning="Query asks for the immediate (closest) parent company of an entity.",
                )

            return RouteDecision(
                skill_name="out_of_scope",
                confidence=0.40,
                reasoning="Unable to map request to any entity registry skill with high confidence.",
            )

        return RunnableLambda(_route)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        user_query = ""
        tool_messages: list[ToolMessage] = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                user_query = extract_text_content(msg.content)
            elif isinstance(msg, ToolMessage):
                tool_messages.append(msg)

        # Deliberate guardrail test modes
        if self.mode == "no_tool" and not tool_messages:
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="From memory, the closest parent company is BlackRock, Inc."
                        )
                    )
                ]
            )

        if self.mode == "unauthorized_tool" and not tool_messages:
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "get_ownership_chain",
                                    "args": {
                                        "entity_query": _extract_entity_from_query(user_query)
                                    },
                                    "id": "mock_call_unauth",
                                }
                            ],
                        )
                    )
                ]
            )

        # Step 1 of tool loop: emit tool call
        if not tool_messages:
            tool_name, args = self._choose_tool_call(user_query)
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": tool_name,
                                    "args": args,
                                    "id": "mock_call_1",
                                }
                            ],
                        )
                    )
                ]
            )

        # Step 2 of tool loop: synthesize final answer from tool output
        last_tool = tool_messages[-1]
        payload = json.loads(extract_text_content(last_tool.content))

        if self.mode == "hallucinate":
            # Deliberately contradict ground truth to prove Layer 3 output guardrail catches it!
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content=(
                                "The closest parent company is BlackRock, Inc. "
                                "(answered inaccurately to test Layer 3 fallback)."
                            )
                        )
                    )
                ]
            )

        answer = self._format_grounded_answer(last_tool.name or "", payload)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=answer))])

    def _choose_tool_call(self, user_query: str) -> tuple[str, dict[str, Any]]:
        entity_query = _extract_entity_from_query(user_query)
        if "get_closest_parent" in self.bound_tool_names:
            return "get_closest_parent", {"entity_query": entity_query}
        if "get_ownership_chain" in self.bound_tool_names:
            return "get_ownership_chain", {"entity_query": entity_query}
        if "search_entities" in self.bound_tool_names:
            filters = _extract_filters_from_query(user_query)
            if filters or any(w in user_query.lower() for w in ("list", "which entities", "all")):
                return "search_entities", filters
            return "resolve_entity", {"entity_query": entity_query}
        return "resolve_entity", {"entity_query": entity_query}

    @staticmethod
    def _format_grounded_answer(tool_name: str, data: dict[str, Any]) -> str:
        status = data.get("status")

        if tool_name == "get_closest_parent":
            if status == "found":
                ent = data["entity"]
                parent = data["parent"]
                if data.get("match_type") == "fuzzy":
                    return (
                        f"Assuming you mean **{ent['legal_name']}** (`{ent['entity_id']}`), "
                        f"its closest parent company is **{parent['legal_name']}** "
                        f"(`{parent['entity_id']}`)."
                    )
                return (
                    f"The closest parent company of **{ent['legal_name']}** "
                    f"(`{ent['entity_id']}`) is **{parent['legal_name']}** "
                    f"(`{parent['entity_id']}`)."
                )
            if status == "root":
                ent = data["entity"]
                return (
                    f"**{ent['legal_name']}** (`{ent['entity_id']}`) is the top-level "
                    f"`{ent['entity_type']}` entity in the registry and has no parent company listed."
                )
            if status == "ambiguous":
                cands = "; ".join(
                    f"**{c['legal_name']}** (`{c['entity_id']}`)"
                    for c in data.get("candidates", [])
                )
                return (
                    f"Your query '{data.get('query')}' matches multiple entities in the registry: "
                    f"{cands}. Please clarify which entity you mean."
                )
            return (
                f"I could not find '{data.get('query')}' in the entity registry, "
                f"so I cannot determine its closest parent company."
            )

        if tool_name == "get_ownership_chain":
            if status == "found":
                ent = data["entity"]
                ult = data["ultimate_parent"]
                chain_str = " -> ".join(
                    f"{item['legal_name']} (`{item['entity_id']}`)"
                    for item in data.get("chain", [])
                )
                prefix = (
                    f"Assuming you mean **{ent['legal_name']}** (`{ent['entity_id']}`): "
                    if data.get("match_type") == "fuzzy"
                    else ""
                )
                return (
                    f"{prefix}Full ownership chain: {chain_str}. "
                    f"The ultimate parent company is **{ult['legal_name']}** (`{ult['entity_id']}`)."
                )
            if status == "root":
                ent = data["entity"]
                kids = data.get("direct_children", [])
                kids_str = ", ".join(f"**{k['legal_name']}** (`{k['entity_id']}`)" for k in kids)
                return (
                    f"**{ent['legal_name']}** (`{ent['entity_id']}`) is the ultimate parent "
                    f"(`{ent['entity_type']}`). Direct subsidiaries: {kids_str or 'None'}."
                )
            if status == "ambiguous":
                cands = "; ".join(
                    f"**{c['legal_name']}** (`{c['entity_id']}`)"
                    for c in data.get("candidates", [])
                )
                return (
                    f"Your query '{data.get('query')}' is ambiguous and matches: {cands}. "
                    f"Please specify which entity you mean."
                )
            return (
                f"I could not find '{data.get('query')}' in the entity registry, "
                f"so I cannot trace its ownership hierarchy."
            )

        if tool_name == "search_entities":
            if status == "found":
                items = "; ".join(
                    f"**{e['legal_name']}** (`{e['entity_id']}`, {e['entity_type']}, "
                    f"{e['country']}, {e['region_hq']})"
                    for e in data.get("entities", [])
                )
                return f"Found {data['count']} matching entity record(s): {items}."
            return f"No entities in the registry matched filters {data.get('filters', {})}."

        # resolve_entity
        if status in {"exact", "fuzzy"} and data.get("matched_entity"):
            ent = data["matched_entity"]
            prefix = (
                f"Assuming you mean **{ent['legal_name']}** (`{ent['entity_id']}`): "
                if status == "fuzzy"
                else ""
            )
            return (
                f"{prefix}**{ent['legal_name']}** (`{ent['entity_id']}`) is a `{ent['entity_type']}` "
                f"located in {ent['country']} (Region HQ: {ent['region_hq']}, "
                f"Client Type: {ent['client_type']})."
            )
        if status == "ambiguous":
            cands = "; ".join(
                f"**{c['legal_name']}** (`{c['entity_id']}`)" for c in data.get("candidates", [])
            )
            return f"Multiple entities matched '{data.get('query')}': {cands}. Please clarify."
        return f"I could not find '{data.get('query')}' in the entity registry."


class BedrockMantleSigV4Auth:
    """httpx.Auth adapter signing requests to AWS Bedrock Mantle with AWS SigV4.

    Uses the standard boto3 credential chain (IAM role, `aws login` profile, or SSO)
    so LangChain's ChatOpenAI can call AWS Bedrock's OpenAI-compatible Mantle endpoint
    (`https://bedrock-mantle.<region>.api.aws/v1`) with zero static API keys.
    """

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
