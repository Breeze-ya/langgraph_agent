import re

from app.config.env import load_env_file
from app.graph.state import AgentState
from app.llm.client import invoke_json
from app.prompts.critic_prompt import CRITIC_SYSTEM_PROMPT, build_critic_prompt


REQUIRED_SECTIONS = ["研究不足", "发展趋势", "参考文献"]
STRONG_CLAIMS = ["性能最好", "显著提升", "最优", "state-of-the-art", "best"]
DEEP_ANALYSIS_TERMS = ["深度实验", "重点精读", "实验分析", "消融", "显著提升"]
CITATION_PATTERN = re.compile(r"\[(full_text|abstract_only|metadata_only):\s*([^\],]+)")
PLACEHOLDER_PAPER_IDS = {"paper_id", "<paper_id>", "论文id", "论文_id"}


def _result(
    passed: bool,
    error_type: str,
    reason: str,
    suggestions: list[str],
    next_node: str,
    critic_mode: str = "deterministic",
    details: dict | None = None,
) -> AgentState:
    return {
        "reflection_result": {
            "pass": passed,
            "error_type": error_type,
            "reason": reason,
            "suggestions": suggestions,
            **(details or {}),
        },
        "revision_suggestions": suggestions,
        "current_step": "critic_review",
        "active_agent": "critic_agent",
        "next_node": next_node,
        "critic_mode": critic_mode,
    }


def _lines_with(report: str, needle: str) -> list[str]:
    return [line for line in report.splitlines() if needle and needle in line]


def critic_agent_node(state: AgentState) -> AgentState:
    draft_report = state.get("draft_report", "")
    literature_matrix = state.get("literature_matrix", [])
    if not draft_report:
        return _result(
            False,
            "structure_error",
            "没有 draft_report，无法进行校验。",
            ["先由 Writer Agent 生成 draft_report。"],
            "writer_agent",
        )

    for section in REQUIRED_SECTIONS:
        if section not in draft_report:
            return _result(
                False,
                "structure_error",
                f"综述结构缺少“{section}”部分。",
                [f"补充“{section}”部分。"],
                "writer_agent",
            )

    for row in literature_matrix:
        paper_id = row.get("paper_id", "")
        level = row.get("evidence_level", "")
        marker = f"[{level}: {paper_id}]"
        if level == "full_text" and marker not in draft_report:
            return _result(
                False,
                "missing_literature",
                f"遗漏重要全文论文：{paper_id}",
                [f"在正文中补充 {paper_id} 的证据标记和分析。"],
                "query_planner_agent",
            )
        if level == "abstract_only":
            checked_lines = _lines_with(draft_report, paper_id) + _lines_with(
                draft_report, row.get("title", "")
            )
            if any(term in line for line in checked_lines for term in DEEP_ANALYSIS_TERMS):
                return _result(
                    False,
                    "evidence_misuse",
                    "摘要级论文被写成了全文级实验或精读分析。",
                    [f"将 {paper_id} 的表述限制为趋势分析或主题归类。"],
                    "writer_agent",
                )

    citation_error = _validate_citation_markers(draft_report, literature_matrix)
    if citation_error:
        return _result(
            False,
            citation_error[0],
            citation_error[1],
            [citation_error[2]],
            "writer_agent",
        )

    for line in draft_report.splitlines():
        lower_line = line.lower()
        if any(term in line or term in lower_line for term in STRONG_CLAIMS):
            if "[" not in line:
                return _result(
                    False,
                    "unsupported_claim",
                    "存在没有证据标记支撑的强结论。",
                    ["为强结论补充 paper_id 和 evidence_level 标记，或删除该结论。"],
                    "writer_agent",
                )

    semantic_review = _run_semantic_review(state)
    if semantic_review and not semantic_review.get("pass", False):
        suggestions = [str(item) for item in semantic_review.get("suggestions", []) if item]
        return _result(
            False,
            str(semantic_review.get("error_type") or "unsupported_claim"),
            str(semantic_review.get("reason") or "证据语义审核未通过。"),
            suggestions or ["根据原文证据卡重写相关段落。"],
            "writer_agent",
            critic_mode="llm_evidence_review",
            details={
                "quality_score": semantic_review.get("quality_score"),
                "unsupported_claims": semantic_review.get("unsupported_claims", []),
            },
        )

    return _result(
        True,
        "pass",
        "规则检查和原文证据审核通过。" if semantic_review else "规则检查通过。",
        [],
        "final_report",
        critic_mode="llm_evidence_review" if semantic_review else "deterministic",
        details={"quality_score": semantic_review.get("quality_score")} if semantic_review else None,
    )


def _validate_citation_markers(
    report: str,
    literature_matrix: list[dict],
) -> tuple[str, str, str] | None:
    expected = {
        str(row.get("paper_id")): str(row.get("evidence_level"))
        for row in literature_matrix
        if row.get("paper_id")
    }
    for level, paper_id in CITATION_PATTERN.findall(report):
        paper_id = paper_id.strip()
        if paper_id.lower() in PLACEHOLDER_PAPER_IDS:
            continue
        if paper_id not in expected:
            return (
                "citation_mismatch",
                f"引用了不在文献矩阵中的论文：{paper_id}",
                f"删除该引用，或先将 {paper_id} 纳入文献矩阵并建立证据卡。",
            )
        if expected[paper_id] != level:
            return (
                "evidence_misuse",
                f"{paper_id} 的引用等级为 {level}，但实际等级是 {expected[paper_id]}。",
                f"将 {paper_id} 的证据标记改为 [{expected[paper_id]}: {paper_id}]。",
            )
    return None


def _run_semantic_review(state: AgentState) -> dict | None:
    evidence_cards = state.get("evidence_cards", [])
    if not evidence_cards:
        return None
    load_env_file()
    import os

    if not os.getenv("LLM_API_KEY"):
        return None
    try:
        result = invoke_json(
            system_prompt=CRITIC_SYSTEM_PROMPT,
            user_prompt=build_critic_prompt(
                state.get("draft_report", ""),
                state.get("literature_matrix", []),
                state.get("section_evidence", []),
                evidence_cards,
            ),
            temperature=0.0,
        )
    except Exception:
        return None
    if not isinstance(result, dict) or "pass" not in result:
        return None
    return result
