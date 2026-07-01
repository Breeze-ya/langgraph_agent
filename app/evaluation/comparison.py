from app.evaluation.schemas import BatchEvaluationReport, VersionComparison


def compare_batch_reports(
    current: BatchEvaluationReport,
    baseline: BatchEvaluationReport,
) -> VersionComparison:
    baseline_scores = {
        item.case_id: item.overall_score
        for item in baseline.cases
        if item.overall_score is not None
    }
    current_scores = {
        item.case_id: item.overall_score
        for item in current.cases
        if item.overall_score is not None
    }
    baseline_costs = {item.case_id: item.estimated_cost for item in baseline.cases}
    current_costs = {item.case_id: item.estimated_cost for item in current.cases}
    shared_case_ids = sorted(set(current_scores) & set(baseline_scores))
    improved = 0
    regressed = 0
    unchanged = 0
    for case_id in shared_case_ids:
        delta = current_scores[case_id] - baseline_scores[case_id]
        if delta > 0.01:
            improved += 1
        elif delta < -0.01:
            regressed += 1
        else:
            unchanged += 1
    baseline_average = _average(
        [baseline_scores[case_id] for case_id in shared_case_ids]
    )
    current_average = _average(
        [current_scores[case_id] for case_id in shared_case_ids]
    )
    baseline_cost = round(
        sum(baseline_costs.get(case_id, 0) for case_id in shared_case_ids),
        8,
    )
    current_cost = round(
        sum(current_costs.get(case_id, 0) for case_id in shared_case_ids),
        8,
    )
    return VersionComparison(
        baseline_version=baseline.evaluation_version,
        current_version=current.evaluation_version,
        baseline_average_score=baseline_average,
        current_average_score=current_average,
        score_delta=round(current_average - baseline_average, 2),
        improved_cases=improved,
        regressed_cases=regressed,
        unchanged_cases=unchanged,
        baseline_estimated_cost=baseline_cost,
        current_estimated_cost=current_cost,
        cost_delta=round(current_cost - baseline_cost, 8),
    )


def _average(values: list[float]) -> float:
    return round(sum(values) / len(values), 2) if values else 0.0
