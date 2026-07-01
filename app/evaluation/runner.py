from datetime import datetime
from uuid import uuid4

from app.evaluation.evidence_metrics import evaluate_evidence
from app.evaluation.llm_judge import judge_metrics, run_llm_judge
from app.evaluation.report_metrics import evaluate_report
from app.evaluation.retrieval_metrics import evaluate_retrieval
from app.evaluation.schemas import (
    BenchmarkCase,
    DimensionScore,
    EvaluationResult,
    MetricResult,
)
from app.evaluation.system_metrics import evaluate_system
from app.llm.usage import (
    current_usage_events,
    finish_usage_capture,
    start_usage_capture,
    summarize_usage,
    usage_capture_active,
)


EVALUATION_VERSION = "phase2-v1"
DIMENSION_SPECS = {
    "retrieval": ("检索质量", 0.25),
    "evidence": ("全文与证据质量", 0.30),
    "report": ("综述质量", 0.35),
    "system": ("系统效率与稳定性", 0.10),
}


def evaluate_state(
    state: dict,
    benchmark_case: BenchmarkCase | None = None,
    evaluation_version: str = EVALUATION_VERSION,
    include_llm_judge: bool = False,
) -> EvaluationResult:
    retrieval_metrics, gates = evaluate_retrieval(state, benchmark_case)
    metrics = [
        *retrieval_metrics,
        *evaluate_evidence(state),
        *evaluate_report(state),
        *evaluate_system(state),
    ]
    owned_usage_capture = None
    if include_llm_judge and not usage_capture_active():
        owned_usage_capture = start_usage_capture(
            node="evaluation_batch",
            run_id=str(state.get("run_id") or ""),
        )
    llm_judge = run_llm_judge(state) if include_llm_judge else None
    judge_usage_events = (
        finish_usage_capture(owned_usage_capture)
        if owned_usage_capture is not None
        else current_usage_events()
    )
    if llm_judge:
        metrics.extend(judge_metrics(llm_judge))
    dimensions = [
        DimensionScore(
            key=key,
            label=label,
            score=_dimension_score(metrics, key),
            weight=weight,
        )
        for key, (label, weight) in DIMENSION_SPECS.items()
    ]
    overall_score = round(
        sum(item.score * item.weight for item in dimensions),
        2,
    )
    failed_gates = [gate for gate in gates if not gate.passed]
    failed_metrics = [metric for metric in metrics if not metric.passed]
    judge_hard_failure = bool(
        llm_judge
        and llm_judge.status == "completed"
        and (
            float(llm_judge.groundedness_score or 0) < 50
            or float(llm_judge.hallucination_risk_score or 0) > 50
        )
    )
    if failed_gates or judge_hard_failure or overall_score < 70:
        status = "failed"
    elif overall_score < 85 or failed_metrics:
        status = "warning"
    else:
        status = "passed"

    warnings = [f"硬门禁失败：{gate.label}" for gate in failed_gates]
    warnings.extend(
        f"指标未达标：{metric.label}（{metric.score:.2f}）"
        for metric in failed_metrics
    )
    if llm_judge and llm_judge.status in {"skipped", "error"}:
        warnings.append(llm_judge.reason)
    usage_summary = summarize_usage(
        [
            *[dict(item) for item in state.get("llm_usage", [])],
            *judge_usage_events,
        ]
    )
    return EvaluationResult(
        evaluation_id=str(uuid4()),
        run_id=str(state.get("run_id") or ""),
        research_topic=str(state.get("research_topic") or ""),
        evaluation_version=evaluation_version,
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        status=status,
        overall_score=overall_score,
        dimensions=dimensions,
        hard_gates=gates,
        metrics=metrics,
        warnings=warnings,
        diagnostics={**_diagnostics(state), "llm_usage": usage_summary},
        llm_judge=llm_judge,
        llm_usage_summary=usage_summary,
    )


def _dimension_score(metrics: list[MetricResult], dimension: str) -> float:
    selected = [metric for metric in metrics if metric.dimension == dimension]
    total_weight = sum(metric.weight for metric in selected)
    if total_weight <= 0:
        return 0.0
    return round(
        sum(metric.score * metric.weight for metric in selected) / total_weight,
        2,
    )


def _diagnostics(state: dict) -> dict:
    timings = [
        item for item in state.get("node_timings", []) if isinstance(item, dict)
    ]
    total_ms = round(
        sum(_number(item.get("duration_ms")) for item in timings),
        2,
    )
    slowest = max(
        timings,
        key=lambda item: _number(item.get("duration_ms")),
        default=None,
    )
    return {
        "ablation_variant": state.get("ablation_variant", "full"),
        "candidate_count": len(state.get("paper_candidates", [])),
        "selected_count": len(state.get("selected_papers", [])),
        "evidence_card_count": len(state.get("evidence_cards", [])),
        "citation_matrix_count": len(state.get("literature_matrix", [])),
        "node_execution_count": len(timings),
        "node_total_ms": total_ms,
        "slowest_node": slowest.get("node") if slowest else None,
        "slowest_node_ms": _number(slowest.get("duration_ms")) if slowest else None,
    }


def _number(value) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0
