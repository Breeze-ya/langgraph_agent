from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from app.evaluation.repository import EvaluationRepository
from app.evaluation.runner import EVALUATION_VERSION, evaluate_state
from app.evaluation.schemas import (
    BatchCaseResult,
    BatchEvaluationReport,
    BenchmarkCase,
)
from app.storage.sqlite_store import SQLiteStateStore


def run_batch_evaluation(
    cases: list[BenchmarkCase],
    benchmark_path: str | Path,
    state_store: SQLiteStateStore,
    repository: EvaluationRepository,
    evaluation_version: str = EVALUATION_VERSION,
    include_llm_judge: bool = False,
) -> BatchEvaluationReport:
    results: list[BatchCaseResult] = []
    runs = state_store.list_runs(limit=1000)
    for case in cases:
        state = _latest_complete_state(case.research_topic, runs, state_store)
        if state is None:
            results.append(
                BatchCaseResult(
                    case_id=case.case_id,
                    research_topic=case.research_topic,
                    status="missing_run",
                    warnings=["本地 workflow_runs 中没有同主题的完整报告。"],
                )
            )
            continue
        evaluation = evaluate_state(
            state,
            benchmark_case=case,
            evaluation_version=evaluation_version,
            include_llm_judge=include_llm_judge,
        )
        repository.save(evaluation)
        results.append(
            BatchCaseResult(
                case_id=case.case_id,
                research_topic=case.research_topic,
                run_id=evaluation.run_id,
                status=evaluation.status,
                overall_score=evaluation.overall_score,
                dimension_scores={
                    item.key: item.score for item in evaluation.dimensions
                },
                warnings=evaluation.warnings,
                total_tokens=int(evaluation.llm_usage_summary.get("total_tokens", 0)),
                estimated_cost=float(
                    evaluation.llm_usage_summary.get("estimated_cost", 0)
                ),
                currency=str(evaluation.llm_usage_summary.get("currency", "CNY")),
            )
        )

    scores = [item.overall_score for item in results if item.overall_score is not None]
    status_counts = Counter(item.status for item in results)
    total_tokens = sum(item.total_tokens for item in results)
    total_cost = round(sum(item.estimated_cost for item in results), 8)
    currency = next((item.currency for item in results if item.currency), "CNY")
    return BatchEvaluationReport(
        batch_id=str(uuid4()),
        evaluation_version=evaluation_version,
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        benchmark_path=str(Path(benchmark_path)),
        total_cases=len(cases),
        evaluated_cases=len(scores),
        missing_cases=status_counts.get("missing_run", 0),
        average_score=round(sum(scores) / len(scores), 2) if scores else 0.0,
        status_counts=dict(status_counts),
        cases=results,
        total_tokens=total_tokens,
        total_estimated_cost=total_cost,
        currency=currency,
    )


def _latest_complete_state(
    topic: str,
    runs: list[dict],
    state_store: SQLiteStateStore,
) -> dict | None:
    normalized_topic = _normalize_topic(topic)
    for run in runs:
        if _normalize_topic(run.get("research_topic")) != normalized_topic:
            continue
        state = state_store.load_run(str(run["run_id"]))
        if state.get("final_report"):
            state.setdefault("run_id", str(run["run_id"]))
            return state
    return None


def _normalize_topic(value: object) -> str:
    return " ".join(str(value or "").lower().split())
