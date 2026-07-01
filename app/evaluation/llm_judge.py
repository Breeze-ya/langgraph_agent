import os

from app.config.env import load_env_file
from app.evaluation.schemas import LLMJudgeResult, MetricResult, UnsupportedClaim
from app.llm.client import invoke_json
from app.prompts.evaluation_prompt import (
    EVALUATION_JUDGE_SYSTEM_PROMPT,
    build_evaluation_judge_prompt,
)


def run_llm_judge(state: dict) -> LLMJudgeResult:
    load_env_file()
    if not _enabled():
        return LLMJudgeResult(
            status="skipped",
            reason="EVALUATION_LLM_JUDGE_ENABLED 已关闭。",
        )
    if not os.getenv("LLM_API_KEY"):
        return LLMJudgeResult(
            status="skipped",
            reason="缺少 LLM_API_KEY，已保留确定性评估结果。",
        )
    if not state.get("final_report") or not state.get("evidence_cards"):
        return LLMJudgeResult(
            status="skipped",
            reason="缺少最终报告或原文证据卡，无法执行证据约束评估。",
        )

    model = os.getenv("EVALUATION_LLM_MODEL") or os.getenv(
        "LLM_MODEL",
        "deepseek-chat",
    )
    try:
        raw = invoke_json(
            system_prompt=EVALUATION_JUDGE_SYSTEM_PROMPT,
            user_prompt=build_evaluation_judge_prompt(state),
            temperature=0.0,
            model_name=model,
        )
        return LLMJudgeResult(
            status="completed",
            passed=bool(raw.get("passed", False)),
            model=model,
            groundedness_score=_score(raw.get("groundedness_score")),
            synthesis_score=_score(raw.get("synthesis_score")),
            coverage_score=_score(raw.get("coverage_score")),
            hallucination_risk_score=_score(raw.get("hallucination_risk_score")),
            unsupported_claims=_claims(raw.get("unsupported_claims")),
            strengths=_strings(raw.get("strengths")),
            recommendations=_strings(raw.get("recommendations")),
        )
    except Exception as exc:
        return LLMJudgeResult(
            status="error",
            model=model,
            reason=f"LLM Judge 调用失败：{exc}",
        )


def judge_metrics(result: LLMJudgeResult) -> list[MetricResult]:
    if result.status != "completed":
        return []
    return [
        _metric(
            "llm_groundedness",
            "LLM Judge 证据支持度",
            result.groundedness_score,
            ">=75",
        ),
        _metric(
            "llm_cross_paper_synthesis",
            "LLM Judge 跨论文综合度",
            result.synthesis_score,
            ">=75",
        ),
        _metric(
            "llm_key_evidence_coverage",
            "LLM Judge 关键证据覆盖度",
            result.coverage_score,
            ">=75",
        ),
        MetricResult(
            key="llm_hallucination_safety",
            label="LLM Judge 幻觉安全度",
            dimension="report",
            score=round(100 - float(result.hallucination_risk_score or 0), 2),
            weight=0.25,
            passed=float(result.hallucination_risk_score or 0) <= 20,
            value=result.hallucination_risk_score,
            target="风险<=20",
            details=[
                f"{claim.claim}：{claim.reason}"
                for claim in result.unsupported_claims
            ],
        ),
    ]


def _metric(key: str, label: str, score: float | None, target: str) -> MetricResult:
    value = float(score or 0)
    return MetricResult(
        key=key,
        label=label,
        dimension="report",
        score=value,
        weight=0.25,
        passed=value >= 75,
        value=value,
        target=target,
    )


def _enabled() -> bool:
    return os.getenv("EVALUATION_LLM_JUDGE_ENABLED", "true").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def _score(value: object) -> float:
    try:
        return round(max(0.0, min(100.0, float(value or 0))), 2)
    except (TypeError, ValueError):
        return 0.0


def _claims(value: object) -> list[UnsupportedClaim]:
    if not isinstance(value, list):
        return []
    claims = []
    for item in value[:20]:
        if isinstance(item, dict):
            claims.append(
                UnsupportedClaim(
                    claim=str(item.get("claim") or "未提供"),
                    reason=str(item.get("reason") or "未提供"),
                    paper_ids=_strings(item.get("paper_ids")),
                )
            )
        elif item:
            claims.append(
                UnsupportedClaim(
                    claim=str(item),
                    reason="LLM Judge 标记为缺少证据支持。",
                )
            )
    return claims


def _strings(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if item][:20]
