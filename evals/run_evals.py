"""DeepEval (GEval) Runner tied directly to each Markdown skill's Acceptance Criteria.

Usage:
    # Full live run (Agent on AWS Bedrock + DeepEval GEval Judge on AWS Bedrock):
    LLM_PROVIDER=bedrock EVAL_JUDGE_PROVIDER=bedrock uv run python -m evals.run_evals

    # Fast deterministic smoke check (checks routing + tool grounding without LLM judge):
    LLM_PROVIDER=mock uv run python -m evals.run_evals --dry-run

Generates `evals/latest_report.json` which feeds CI gating and Streamlit Tab 3.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase

try:
    from deepeval.test_case import SingleTurnParams as EvalParam
except ImportError:  # fallback for older deepeval versions
    from deepeval.test_case import LLMTestCaseParams as EvalParam

from app.agent.orchestrator import AgentOrchestrator
from app.config import get_settings
from app.data.database import DatabaseManager
from app.data.repository import EntityRepository
from app.llm.factory import build_chat_model
from app.llm.pricing import estimate_cost_usd
from app.skills.loader import SkillDefinition, SkillRegistry
from evals.bedrock_judge import BedrockDeepEvalLLM

GOLDEN_DATASET_PATH = Path(__file__).resolve().parent / "golden_dataset.json"


def build_geval_metrics(skill: SkillDefinition, judge_model: Any) -> list[GEval]:
    """Construct DeepEval GEval metrics dynamically from a Markdown skill's Acceptance Criteria."""
    criteria_steps = list(skill.acceptance_criteria) or [
        "Verify the answer directly satisfies the user's question.",
        "Verify the answer is grounded in the retrieval context (tool output).",
    ]

    acceptance_metric = GEval(
        name=f"SkillAcceptanceCriteria[{skill.name}]",
        evaluation_steps=criteria_steps,
        evaluation_params=[
            EvalParam.INPUT,
            EvalParam.ACTUAL_OUTPUT,
            EvalParam.EXPECTED_OUTPUT,
            EvalParam.RETRIEVAL_CONTEXT,
        ],
        model=judge_model,
        threshold=0.80,
        async_mode=False,
    )

    grounding_metric = GEval(
        name="FactualGroundingAndAbstention",
        criteria=(
            "Evaluate whether the actual output is 100% factually consistent with the "
            "retrieval context (authoritative Python tool output). Penalize heavily if the "
            "output confuses immediate/closest parent with ultimate parent, fabricates an "
            "entity or parent not in the retrieval context, or fails to abstain when the "
            "tool reports status='not_found'."
        ),
        evaluation_params=[
            EvalParam.INPUT,
            EvalParam.ACTUAL_OUTPUT,
            EvalParam.EXPECTED_OUTPUT,
            EvalParam.RETRIEVAL_CONTEXT,
        ],
        model=judge_model,
        threshold=0.80,
        async_mode=False,
    )
    return [acceptance_metric, grounding_metric]


def run_evaluation(dry_run: bool = False, pass_threshold: float = 0.80) -> dict[str, Any]:
    settings = get_settings()
    db = DatabaseManager(settings.resolved_db_path, settings.resolved_csv_path)
    db.initialize()
    repo = EntityRepository(db)

    skill_registry = SkillRegistry(settings.resolved_skills_dir)
    skill_registry.load_all()

    llm, model_id = build_chat_model(settings)
    orchestrator = AgentOrchestrator(
        settings=settings,
        repo=repo,
        skill_registry=skill_registry,
        llm=llm,
        model_id=model_id,
    )

    judge_model: Any = None
    judge_label = "dry-run (deterministic assertions)"
    if not dry_run:
        if settings.eval_judge_provider in {"bedrock_mantle", "bedrock"}:
            judge_model = BedrockDeepEvalLLM(settings)
            judge_label = judge_model.get_model_name()
        else:
            judge_model = settings.openai_model
            judge_label = f"openai/{settings.openai_model}"

    dataset = json.loads(GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    passed_cases = 0
    total_agent_in_tokens = 0
    total_agent_out_tokens = 0
    total_agent_cost = 0.0

    for case in dataset:
        response = orchestrator.run(case["input"])
        total_agent_in_tokens += response.usage.input_tokens or 0
        total_agent_out_tokens += response.usage.output_tokens or 0
        total_agent_cost += response.usage.estimated_cost_usd
        actual_skill = response.skill.skill_name if response.skill else "none"
        routing_ok = actual_skill == case["expected_skill"]

        tool_contexts = [
            json.dumps({"tool": tc.tool_name, "args": tc.arguments, "result": tc.result})
            for tc in response.tool_calls
        ]

        from app.guardrails.output_guard import _normalize_for_match

        answer_norm = _normalize_for_match(response.answer)
        must_contain_ok = all(
            _normalize_for_match(tok) in answer_norm for tok in case.get("must_contain", [])
        )
        must_not_contain_ok = all(
            _normalize_for_match(tok) not in answer_norm for tok in case.get("must_not_contain", [])
        )
        deterministic_ok = routing_ok and must_contain_ok and must_not_contain_ok

        skill_def = skill_registry.get(case["skill"])
        assert skill_def is not None

        metric_scores: dict[str, float] = {}
        metric_reasons: dict[str, str] = {}
        geval_passed = True

        if not dry_run:
            test_case = LLMTestCase(
                input=case["input"],
                actual_output=response.answer,
                expected_output=case["expected_output"],
                retrieval_context=tool_contexts or ["No tool invoked."],
            )
            for metric in build_geval_metrics(skill_def, judge_model):
                metric.measure(test_case)
                score = round(float(metric.score or 0.0), 4)
                metric_scores[metric.name] = score
                metric_reasons[metric.name] = str(metric.reason or "")
                if not metric.is_successful():
                    geval_passed = False

        case_passed = deterministic_ok and geval_passed
        if case_passed:
            passed_cases += 1

        results.append(
            {
                "id": case["id"],
                "expected_skill": case["expected_skill"],
                "actual_skill": actual_skill,
                "routing_ok": routing_ok,
                "deterministic_ok": deterministic_ok,
                "fallback_used": response.fallback_used,
                "passed": case_passed,
                "agent_tokens": (response.usage.input_tokens or 0)
                + (response.usage.output_tokens or 0),
                "agent_cost_usd": response.usage.estimated_cost_usd,
                "geval_scores": metric_scores,
                "geval_reasons": metric_reasons,
                "input": case["input"],
                "actual_output": response.answer,
            }
        )

    judge_in_tokens = getattr(judge_model, "input_tokens", 0) or 0
    judge_out_tokens = getattr(judge_model, "output_tokens", 0) or 0
    judge_cost = (
        estimate_cost_usd(judge_label, judge_in_tokens, judge_out_tokens) if not dry_run else 0.0
    )
    total_eval_cost = round(total_agent_cost + judge_cost, 6)

    total_cases = len(dataset)
    pass_rate = round(passed_cases / total_cases, 4) if total_cases else 0.0
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "agent_provider": settings.llm_provider,
        "agent_model": model_id,
        "judge_model": judge_label,
        "dry_run": dry_run,
        "total_cases": total_cases,
        "passed_cases": passed_cases,
        "pass_rate": pass_rate,
        "gate_passed": pass_rate >= pass_threshold,
        "cost_summary": {
            "agent_input_tokens": total_agent_in_tokens,
            "agent_output_tokens": total_agent_out_tokens,
            "agent_estimated_cost_usd": round(total_agent_cost, 6),
            "judge_input_tokens": judge_in_tokens,
            "judge_output_tokens": judge_out_tokens,
            "judge_estimated_cost_usd": judge_cost,
            "total_estimated_cost_usd": total_eval_cost,
        },
        "results": results,
    }

    report_path = settings.resolved_eval_report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DeepEval (GEval) suite against skills/*.md.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run routing + deterministic checks only (skip LLM-as-a-judge calls).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.80,
        help="Minimum overall pass rate required for exit code 0.",
    )
    args = parser.parse_args()

    report = run_evaluation(dry_run=args.dry_run, pass_threshold=args.threshold)
    print(
        f"Eval complete: {report['passed_cases']}/{report['total_cases']} passed "
        f"({report['pass_rate']:.1%}) | Judge: {report['judge_model']} | "
        f"Report: evals/latest_report.json"
    )
    if not report["gate_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
