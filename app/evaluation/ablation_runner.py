from datetime import datetime
from pathlib import Path
from uuid import uuid4

from app.evaluation.ablation_config import ABLATION_VARIANTS
from app.evaluation.repository import EvaluationRepository
from app.evaluation.runner import EVALUATION_VERSION, evaluate_state
from app.evaluation.schemas import (
    AblationReport,
    AblationVariantResult,
    BatchCaseResult,
    BenchmarkCase,
)
from app.storage.sqlite_store import SQLiteStateStore


def run_ablation_evaluation(
    cases: list[BenchmarkCase],
    benchmark_path: str | Path,
    state_store: SQLiteStateStore,
    repository: EvaluationRepository,
    evaluation_version: str = EVALUATION_VERSION,
    include_llm_judge: bool = False,
) -> AblationReport:
    state_index = _build_state_index(state_store)
    variant_results: list[AblationVariantResult] = []
    for variant_id, config in ABLATION_VARIANTS.items():
        case_results: list[BatchCaseResult] = []
        for case in cases:
            state = state_index.get((_normalize(case.research_topic), variant_id))
            if state is None:
                case_results.append(
                    BatchCaseResult(
                        case_id=case.case_id,
                        research_topic=case.research_topic,
                        status="missing_run",
                        warnings=[f"缺少消融变体 {variant_id} 的完整运行。"],
                    )
                )
                continue
            result = evaluate_state(
                state,
                benchmark_case=case,
                evaluation_version=evaluation_version,
                include_llm_judge=include_llm_judge,
            )
            repository.save(result)
            case_results.append(
                BatchCaseResult(
                    case_id=case.case_id,
                    research_topic=case.research_topic,
                    run_id=result.run_id,
                    status=result.status,
                    overall_score=result.overall_score,
                    dimension_scores={item.key: item.score for item in result.dimensions},
                    warnings=result.warnings,
                    total_tokens=int(result.llm_usage_summary.get("total_tokens", 0)),
                    estimated_cost=float(
                        result.llm_usage_summary.get("estimated_cost", 0)
                    ),
                    currency=str(result.llm_usage_summary.get("currency", "CNY")),
                )
            )
        scores = [item.overall_score for item in case_results if item.overall_score is not None]
        variant_results.append(
            AblationVariantResult(
                variant_id=variant_id,
                label=config.label,
                evaluated_cases=len(scores),
                missing_cases=len(case_results) - len(scores),
                average_score=_average(scores),
                cases=case_results,
                average_tokens=_average(
                    [float(item.total_tokens) for item in case_results if item.overall_score is not None]
                ),
                total_estimated_cost=round(
                    sum(item.estimated_cost for item in case_results),
                    8,
                ),
                currency=next(
                    (item.currency for item in case_results if item.currency),
                    "CNY",
                ),
            )
        )

    _apply_paired_deltas(variant_results)
    return AblationReport(
        experiment_id=str(uuid4()),
        evaluation_version=evaluation_version,
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        benchmark_path=str(Path(benchmark_path)),
        variants=variant_results,
    )


def _build_state_index(state_store: SQLiteStateStore) -> dict[tuple[str, str], dict]:
    index: dict[tuple[str, str], dict] = {}
    for run in state_store.list_runs(limit=5000):
        state = state_store.load_run(str(run["run_id"]))
        if not state.get("final_report"):
            continue
        topic = _normalize(state.get("research_topic") or run.get("research_topic"))
        variant = str(state.get("ablation_variant") or "full")
        key = (topic, variant)
        if key not in index:
            state.setdefault("run_id", str(run["run_id"]))
            index[key] = state
    return index


def _apply_paired_deltas(results: list[AblationVariantResult]) -> None:
    full = next((item for item in results if item.variant_id == "full"), None)
    if full is None:
        return
    baseline = {
        item.case_id: item.overall_score
        for item in full.cases
        if item.overall_score is not None
    }
    full.paired_delta_vs_full = 0.0 if baseline else None
    for result in results:
        if result.variant_id == "full":
            continue
        deltas = [
            item.overall_score - baseline[item.case_id]
            for item in result.cases
            if item.overall_score is not None and item.case_id in baseline
        ]
        result.paired_delta_vs_full = _average(deltas) if deltas else None


def _average(values: list[float]) -> float:
    return round(sum(values) / len(values), 2) if values else 0.0


def _normalize(value: object) -> str:
    return " ".join(str(value or "").lower().split())
