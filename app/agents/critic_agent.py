from app.graph.state import AgentState


REQUIRED_SECTIONS = ["研究不足", "发展趋势", "参考文献"]
STRONG_CLAIMS = ["性能最好", "显著提升", "最优", "state-of-the-art", "best"]
DEEP_ANALYSIS_TERMS = ["深度实验", "重点精读", "实验分析", "消融", "显著提升"]


def _result(
    passed: bool,
    error_type: str,
    reason: str,
    suggestions: list[str],
    next_node: str,
) -> AgentState:
    return {
        "reflection_result": {
            "pass": passed,
            "error_type": error_type,
            "reason": reason,
            "suggestions": suggestions,
        },
        "revision_suggestions": suggestions,
        "current_step": "critic_review",
        "active_agent": "critic_agent",
        "next_node": next_node,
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

    return _result(
        True,
        "pass",
        "检查通过。",
        [],
        "final_report",
    )
