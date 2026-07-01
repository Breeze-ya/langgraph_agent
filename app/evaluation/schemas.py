from typing import Any, Literal

from pydantic import BaseModel, Field


EvaluationStatus = Literal["passed", "warning", "failed"]


class MetricResult(BaseModel):
    key: str
    label: str
    dimension: Literal["retrieval", "evidence", "report", "system"]
    score: float = Field(ge=0, le=100)
    weight: float = Field(default=1.0, gt=0)
    passed: bool
    value: float | int | str | None = None
    target: float | int | str | None = None
    numerator: int | None = None
    denominator: int | None = None
    details: list[str] = Field(default_factory=list)


class GateResult(BaseModel):
    key: str
    label: str
    passed: bool
    reason: str


class DimensionScore(BaseModel):
    key: Literal["retrieval", "evidence", "report", "system"]
    label: str
    score: float = Field(ge=0, le=100)
    weight: float = Field(gt=0)


class UnsupportedClaim(BaseModel):
    claim: str
    reason: str
    paper_ids: list[str] = Field(default_factory=list)


class LLMJudgeResult(BaseModel):
    status: Literal["completed", "skipped", "error"]
    passed: bool | None = None
    model: str = ""
    groundedness_score: float | None = Field(default=None, ge=0, le=100)
    synthesis_score: float | None = Field(default=None, ge=0, le=100)
    coverage_score: float | None = Field(default=None, ge=0, le=100)
    hallucination_risk_score: float | None = Field(default=None, ge=0, le=100)
    unsupported_claims: list[UnsupportedClaim] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    reason: str = ""


class EvaluationResult(BaseModel):
    evaluation_id: str
    run_id: str = ""
    research_topic: str = ""
    evaluation_version: str
    created_at: str
    status: EvaluationStatus
    overall_score: float = Field(ge=0, le=100)
    dimensions: list[DimensionScore] = Field(default_factory=list)
    hard_gates: list[GateResult] = Field(default_factory=list)
    metrics: list[MetricResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    llm_judge: LLMJudgeResult | None = None
    llm_usage_summary: dict[str, Any] = Field(default_factory=dict)


class BenchmarkCase(BaseModel):
    case_id: str
    research_topic: str
    expected_keywords: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    min_selected_papers: int = Field(default=1, ge=0)


class BatchCaseResult(BaseModel):
    case_id: str
    research_topic: str
    run_id: str = ""
    status: EvaluationStatus | Literal["missing_run"]
    overall_score: float | None = None
    dimension_scores: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    total_tokens: int = 0
    estimated_cost: float = 0.0
    currency: str = "CNY"


class VersionComparison(BaseModel):
    baseline_version: str
    current_version: str
    baseline_average_score: float
    current_average_score: float
    score_delta: float
    improved_cases: int
    regressed_cases: int
    unchanged_cases: int
    baseline_estimated_cost: float = 0.0
    current_estimated_cost: float = 0.0
    cost_delta: float = 0.0


class BatchEvaluationReport(BaseModel):
    batch_id: str
    evaluation_version: str
    created_at: str
    benchmark_path: str
    total_cases: int
    evaluated_cases: int
    missing_cases: int
    average_score: float
    status_counts: dict[str, int] = Field(default_factory=dict)
    cases: list[BatchCaseResult] = Field(default_factory=list)
    comparison: VersionComparison | None = None
    total_tokens: int = 0
    total_estimated_cost: float = 0.0
    currency: str = "CNY"


class AblationVariantResult(BaseModel):
    variant_id: str
    label: str
    evaluated_cases: int
    missing_cases: int
    average_score: float
    paired_delta_vs_full: float | None = None
    cases: list[BatchCaseResult] = Field(default_factory=list)
    average_tokens: float = 0.0
    total_estimated_cost: float = 0.0
    currency: str = "CNY"


class AblationReport(BaseModel):
    experiment_id: str
    evaluation_version: str
    created_at: str
    benchmark_path: str
    variants: list[AblationVariantResult] = Field(default_factory=list)
