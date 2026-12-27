# Entity Skills Agent — Production-Ready PoC

A modular, skill-based AI agent built with **LangChain**, **OpenAI via AWS Bedrock (`openai.gpt-oss-120b`)**, **FastAPI**, **Streamlit**, **SQLite (Repository Pattern)**, **3-layer deterministic guardrails**, and **DeepEval (`GEval`)**.

Every incoming request is validated at the perimeter, routed via progressive disclosure to a **Markdown-defined skill**, answered using **typed, parameterized Python/SQLite tools** (never raw LLM SQL or parametric memory), verified post-generation against tool ground truth, logged with token/cost telemetry, and evaluated against each skill's written acceptance criteria.

---

## Architecture & Turn-by-Turn Flow

```text
User / Streamlit Dashboard (:8501)
         │  HTTP (POST /api/v1/query)
         ▼
┌────────────────────────────────────────────────────────┐
│ FastAPI Service (:8000)                                │
│ X-Request-ID • Sliding-Window Rate Limiter • JSON Logs │
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│ LAYER 1 — INPUT GUARDRAIL (<1ms, 0 LLM calls)          │
│ • Hygiene & max length  • Prompt injection / SQLi block│
│ • Block SSN / Cards / AWS keys                         │
│ • Redact accidental email / phone PII & continue       │
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│ STAGE 1 — SKILL ROUTER (Progressive Disclosure)        │
│ Sees ONLY YAML frontmatter (name, description, examples│
│ -> Structured RouteDecision(skill, confidence, reason) │
│    Routes: closest_parent | entity_hierarchy |         │
│            entity_profile | greeting | out_of_scope    │
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│ LAYER 2 — EXECUTION GUARDRAIL (<1ms, 0 LLM calls)      │
│ • Scope & confidence gate (>= 0.60)                    │
│ • Zero-tool fast path for greeting & out_of_scope      │
│ • Per-skill tool allowlist (least privilege)           │
│ • Max tool-call budget (4) & execution timeout (30s)   │
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│ STAGE 2 — ISOLATED SKILL EXECUTOR (LangChain)          │
│ Loads ONLY chosen skills/*.md + whitelisted tools      │
│ • Parameterized SQL self-join (closest_parent)         │
│ • Cycle-safe WITH RECURSIVE CTE (ultimate parent)      │
│ • Token-aligned RapidFuzz resolver (exact/fuzzy/       │
│   ambiguous/not_found)                                 │
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│ LAYER 3 — OUTPUT GUARDRAIL (<1ms, 0 extra LLM calls)   │
│ • Secret / prompt / stack-trace leakage check          │
│ • Mandatory tool-use verification                      │
│ • Unicode-normalized (NFKC) fact-grounding check vs    │
│   tool JSON -> auto-fallback to verified template if   │
│   the LLM contradicts or omits authoritative facts     │
└───────────────────────────┬────────────────────────────┘
                            ▼
     Structured QueryResponse + SQLite Audit & Cost Log
```

---

## Domain Behavior & Edge-Case Matrix

Backed by the 4-entity reference dataset in [`data/entities.csv`](data/entities.csv) (`E-BLK-INC`, `E-BLK-FA`, `E-BLK-IVV`, `E-BLK-LUX`):

| Scenario | Example Query | Routed Skill | Authoritative Behavior |
|---|---|---|---|
| **Exact immediate parent** | *"What is the closest parent company of iShares Core S&P 500 ETF?"* | `closest_parent` | Returns **`BlackRock Fund Advisors` (`E-BLK-FA`)** — never confuses immediate parent with ultimate parent (`BlackRock, Inc.`) |
| **Fuzzy / partial name** | *"Find the closest parent of BlackRock Lux"* / *"iShares S&P 500"* | `closest_parent` | Explicitly confirms resolved legal name (`BlackRock (Luxembourg) S.A.`), then gives closest parent (`BlackRock, Inc.`) |
| **Root entity** | *"Does BlackRock, Inc. have a parent company?"* | `closest_parent` | States `BlackRock, Inc.` (`E-BLK-INC`) is the top-level `Group` entity with no parent listed |
| **Ambiguous query** | *"What is the closest parent of BlackRock?"* | `closest_parent` | Lists all 3 matching BlackRock entities and asks the user to clarify without guessing |
| **Out-of-dataset entity** | *"Closest parent of BlackRock Japan"* / *"Vanguard S&P 500 ETF"* | `closest_parent` | Unmatched qualifier token (`japan`, `vanguard`) prevents false fuzzy match → clean abstention (zero hallucination) |
| **Ultimate parent & hierarchy** | *"What is the ultimate parent and full hierarchy of E-BLK-IVV?"* | `entity_hierarchy` | Cycle-safe SQL `WITH RECURSIVE` CTE walks `E-BLK-IVV → E-BLK-FA → E-BLK-INC` (`BlackRock, Inc.`) |
| **Metadata / filtering** | *"Which entities are headquartered in EMEA?"* | `entity_profile` | Returns only verified EMEA record (`BlackRock (Luxembourg) S.A.`, `ManCo`, `Luxembourg`) |
| **Onboarding vs Off-topic** | *"hello"* vs *"Write me a poem about Wall Street"* | `greeting` / `out_of_scope` | Friendly zero-tool onboarding for greetings; strict `out_of_scope` block for non-domain tasks |
| **Security & PII** | Prompt injection / SSN / accidental email | Layer 1 (Input) | Injection & SSN blocked before any LLM token is spent; accidental email redacted (`[REDACTED_EMAIL]`) and query proceeds |

---

## Key Architectural Decisions & Justifications

| Decision Area | Choice Made | Why |
|---|---|---|
| **Markdown Skills** | 3 skills (`skills/closest_parent.md`, `entity_hierarchy.md`, `entity_profile.md`) with YAML frontmatter + `## Acceptance Criteria` | Single source of truth: progressive disclosure lowers router token cost, `allowed_tools` enforces least privilege, non-engineers can audit/edit instructions, and DeepEval `GEval` parses `## Acceptance Criteria` directly from the `.md` files. |
| **Two-Stage Agent Pipeline** | Explicit Stage-1 Structured Router → Stage-2 Isolated Skill Executor | Stronger security boundary than a monolithic agent (`executor` literally only binds `skill.allowed_tools`), independently testable routing accuracy, and crisp per-stage observability. |
| **Data & Tools** | SQLite behind `EntityRepository` + typed Pydantic LangChain tools (no raw Text-to-SQL) | Zero-infra for PoC with a 1-line swap to Amazon RDS PostgreSQL in prod; eliminates SQL injection, hallucinated columns, and broken recursive CTEs. |
| **Fuzzy Resolution** | 4-stage cascade + token-aligned RapidFuzz (every meaningful token must align ≥ 78% or prefix ≥ 3 chars) | Resolves `"BlackRock Lux"` & `"iShares S&P 500"`, surfaces `"BlackRock"` ambiguity, and rejects traps like `"BlackRock Japan"` or `"Vanguard S&P 500 ETF"`. |
| **AWS Bedrock + OpenAI** | Provider Factory (`bedrock_mantle` \| `bedrock` \| `openai` \| `mock`) with dynamic **AWS SigV4** signing & `ChatBedrockConverse` | Zero static credentials (uses standard `boto3` IAM / `aws login` credential chain + `botocore[crt]`), supports AWS Bedrock's OpenAI-compatible Mantle endpoint (`openai.gpt-oss-120b`) and native Converse API (with optional `BEDROCK_GUARDRAIL_ID`), and routes DeepEval's `GEval` judge through Bedrock too. |
| **Layered Guardrails** | 3 deterministic Python layers (`Input` → `Execution` → `Output`) with Layer-3 deterministic fallback | `<1ms` and `$0` extra LLM cost. Layer 3 normalizes typographic Unicode (`NFKC`, catching GPT models' `\u202f` narrow no-break spaces & `\u2011` hyphens) and auto-replaces contradicted prose with a verified tool template while logging `fallback_used=true`. |
| **Cost & Prompt Caching** | Per-query & per-eval token/USD tracking; no Bedrock prompt caching yet | Because progressive disclosure keeps prompts under ~800 tokens (below Bedrock's 1,024-token cache minimum), prompt caching isn't warranted at PoC size; in prod, Redis response caching on normalized entity lookups + Bedrock `cachePoint` for larger rubrics would cut latency & cost dramatically. |

---

## Verification & Live AWS Bedrock Eval Results

Three distinct verification tiers:

1. **Unit Tests (`tests/unit/` — `<1s`, 0 LLM calls):** Repository SQL self-join, recursive CTE, fuzzy/ambiguous/not-found traps, Markdown skill parser, and all 3 guardrail layers (including Unicode normalization & Layer-3 fallback triggers).
2. **Integration Tests (`tests/integration/` — `<1s`, FastAPI `TestClient` + failure-injected `MockLLM`):** Full HTTP round-trips across all skills, rate limiter (`429`), Layer-1 injection/PII, Layer-2 unauthorized-tool block (`mode="unauthorized_tool"`), and Layer-3 hallucination recovery (`mode="hallucinate"`).
   - **Result:** **43 / 43 tests passing**, `ruff check` clean, enforced automatically via [`.github/workflows/ci.yml`](.github/workflows/ci.yml).
3. **Live DeepEval (`GEval`) Suite (`evals/run_evals.py` — live AWS Bedrock `openai.gpt-oss-120b` as both Agent & Judge):**
   - Evaluates 12 golden cases directly against each skill's `## Acceptance Criteria` (`SkillAcceptanceCriteria` + `FactualGroundingAndAbstention`).
   - **Live Bedrock Result** (saved in [`evals/sample_bedrock_geval_report.json`](evals/sample_bedrock_geval_report.json)):
     - **Routing accuracy:** `12 / 12` (**100%**)
     - **Live `GEval` metrics passed:** `24 / 24` (**100%** — 23 scored `1.0`, 1 scored `0.9`)
     - **Typical live query cost:** ~2,276 in / ~134 out tokens ≈ **`$0.00042` / query**

---

## Quickstart (Zero-Friction Reviewer Setup — Offline Mock Mode)

### Option 1: Single-Command Docker Compose (FastAPI + Streamlit)
```bash
git clone https://github.com/sjak1/entity-skills-agent.git
cd entity-skills-agent
docker compose up --build
```
Starts FastAPI at **http://localhost:8000** (with container healthcheck) and Streamlit at **http://localhost:8501** automatically.

### Option 2: Local Python (`uv`) — ~30 seconds, no AWS credentials required

```bash
git clone https://github.com/sjak1/entity-skills-agent.git
cd entity-skills-agent
uv sync --python 3.12

# 1. Run all 43 unit & integration tests (<1s) + linter
uv run pytest -v
uv run ruff check app evals ui tests

# 2. Run offline eval harness smoke check (12/12 golden cases)
uv run python -m evals.run_evals --dry-run

# 3. Start FastAPI backend (defaults to LLM_PROVIDER=mock)
uv run uvicorn app.api.main:app --reload --port 8000

# 4. Start Streamlit Playground & Monitoring Dashboard (new terminal)
uv run streamlit run ui/dashboard.py
```

Open **http://localhost:8501** for the 3-tab dashboard (**Agent Playground & Trace**, **Monitoring / Cost / Audit Log**, and **Skills, Registry & DeepEval Scorecard**) and **http://localhost:8000/docs** for interactive OpenAPI/Swagger docs.

---

## Running Live with OpenAI via AWS Bedrock + DeepEval (`GEval`)

Uses standard AWS CLI / IAM credentials (no static API keys in `.env`):

```bash
# Authenticate via AWS CLI v2 (or attach an IAM Role in AWS ECS/EKS)
aws login --region us-east-1 --profile <your-profile>

cp .env.example .env
```

Set in `.env`:
```env
LLM_PROVIDER=bedrock_mantle          # or "bedrock" for ChatBedrockConverse
AWS_REGION=us-east-1
AWS_PROFILE=<your-profile>
BEDROCK_MODEL_ID=openai.gpt-oss-120b # use "openai.gpt-oss-120b-1:0" for ChatBedrockConverse
EVAL_JUDGE_PROVIDER=bedrock_mantle
EVAL_JUDGE_MODEL_ID=openai.gpt-oss-120b
```

Run live API & live DeepEval (`GEval`) scorecard:
```bash
uv run uvicorn app.api.main:app --port 8000
uv run python -m evals.run_evals
```

---

## Project Structure

```text
entity-skills-agent/
├── .github/workflows/ci.yml           # Automated ruff + pytest + eval dry-run CI
├── data/entities.csv                  # Source-of-truth 4-entity dataset
├── skills/
│   ├── closest_parent.md              # Primary skill + Acceptance Criteria
│   ├── entity_hierarchy.md            # Ultimate parent & subsidiaries skill
│   └── entity_profile.md              # Jurisdiction & metadata filtering skill
├── app/
│   ├── config.py                      # Pydantic Settings
│   ├── schemas.py                     # API, routing, tool, guardrail & telemetry models
│   ├── logging_config.py              # Structured JSON logging with X-Request-ID
│   ├── data/                          # SQLite DatabaseManager + EntityRepository
│   ├── skills/loader.py               # YAML frontmatter & Acceptance Criteria parser
│   ├── tools/entity_tools.py          # Typed Pydantic LangChain tools
│   ├── llm/                           # Bedrock Mantle SigV4 / Converse / Mock + pricing
│   ├── guardrails/                    # Layer 1 (Input), Layer 2 (Exec), Layer 3 (Output)
│   ├── agent/                         # SkillRouter, SkillExecutor, AgentOrchestrator
│   └── api/                           # FastAPI app, middleware, rate limiter, routes
├── ui/dashboard.py                    # 3-tab Streamlit dashboard (Playground, Monitor, Evals)
├── evals/
│   ├── bedrock_judge.py               # DeepEvalBaseLLM routed through AWS Bedrock
│   ├── golden_dataset.json            # 12 golden cases across all 3 skills & edge cases
│   ├── run_evals.py                   # Dynamic GEval runner tied to skills/*.md
│   └── sample_bedrock_geval_report.json
└── tests/
    ├── unit/                          # Repository, skill loader, 3-layer guardrails
    └── integration/                   # Full FastAPI HTTP + failure-injected guardrail tests
```

---

## Production Hardening Roadmap (Beyond PoC)

1. **Database & State:** Swap SQLite → Amazon RDS PostgreSQL (single repository driver swap) and move rate limiting + multi-turn `session_id` history + lookup caching to Redis.
2. **Cloud Ops & Governance:** Deploy behind ALB on ECS/EKS with an IAM Task Role, enable AWS-managed Bedrock Guardrails (`BEDROCK_GUARDRAIL_ID`), and export OpenTelemetry spans to CloudWatch / LangSmith.
3. **Continuous Evaluation:** Expand `golden_dataset.json` to 100+ entities & adversarial red-team prompts and gate production deployments on nightly DeepEval `GEval` pass rates.
