import re

from app.evaluation.schemas import MetricResult


REQUIRED_SECTIONS = (
    "研究背景",
    "文献检索与证据分级说明",
    "研究方向分类",
    "代表性论文分析",
    "方法对比",
    "研究不足",
    "发展趋势",
    "参考文献",
)
CITATION_PATTERN = re.compile(
    r"\[(full_text|abstract_only|metadata_only):\s*([^\],]+)"
)
PLACEHOLDERS = {"paper_id", "<paper_id>", "论文id", "论文_id"}


def evaluate_report(state: dict) -> list[MetricResult]:
    report = str(state.get("final_report") or state.get("draft_report") or "")
    matrix = [
        row for row in state.get("literature_matrix", []) if isinstance(row, dict)
    ]
    expected = {
        str(row.get("paper_id")): str(row.get("evidence_level"))
        for row in matrix
        if row.get("paper_id")
    }
    citations = [
        (level, paper_id.strip())
        for level, paper_id in CITATION_PATTERN.findall(report)
        if paper_id.strip().lower() not in PLACEHOLDERS
    ]
    valid = sum(
        1
        for level, paper_id in citations
        if expected.get(paper_id) == level
    )
    cited_ids = {
        paper_id
        for level, paper_id in citations
        if expected.get(paper_id) == level
    }
    present_sections = [section for section in REQUIRED_SECTIONS if section in report]

    citation_validity = (
        _ratio(valid, len(citations))
        if citations
        else (100.0 if not expected else 0.0)
    )
    citation_coverage = (
        _ratio(len(cited_ids), len(expected)) if expected else 100.0
    )
    structure_score = _ratio(len(present_sections), len(REQUIRED_SECTIONS))

    invalid_details = [
        f"{level}: {paper_id}"
        for level, paper_id in citations
        if expected.get(paper_id) != level
    ]
    missing_sections = [
        section for section in REQUIRED_SECTIONS if section not in present_sections
    ]

    return [
        MetricResult(
            key="citation_validity",
            label="引用标记合法率",
            dimension="report",
            score=citation_validity,
            weight=0.40,
            passed=citation_validity == 100.0,
            value=f"{valid}/{len(citations)}",
            target="100%",
            numerator=valid,
            denominator=len(citations),
            details=[f"无效引用：{item}" for item in invalid_details],
        ),
        MetricResult(
            key="matrix_citation_coverage",
            label="文献矩阵引用覆盖率",
            dimension="report",
            score=citation_coverage,
            weight=0.30,
            passed=citation_coverage == 100.0,
            value=f"{len(cited_ids)}/{len(expected)}",
            target="100%",
            numerator=len(cited_ids),
            denominator=len(expected),
        ),
        MetricResult(
            key="section_completeness",
            label="综述章节完整度",
            dimension="report",
            score=structure_score,
            weight=0.30,
            passed=structure_score == 100.0,
            value=f"{len(present_sections)}/{len(REQUIRED_SECTIONS)}",
            target="100%",
            numerator=len(present_sections),
            denominator=len(REQUIRED_SECTIONS),
            details=[f"缺少章节：{section}" for section in missing_sections],
        ),
    ]


def _ratio(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round(min(100.0, numerator / denominator * 100), 2)
