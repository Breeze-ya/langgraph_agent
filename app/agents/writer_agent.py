from collections import Counter

from app.graph.state import AgentState
from app.llm.client import invoke_json
from app.prompts.writer_prompt import WRITER_SYSTEM_PROMPT, build_writer_prompt
from app.tools.config_check_tool import require_config


def _call_llm_for_draft(user_prompt: str) -> dict:
    return invoke_json(
        system_prompt=WRITER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        temperature=0.2,
    )


def _append_evidence_index(report: str, literature_matrix: list[dict]) -> str:
    missing_markers = [
        row
        for row in literature_matrix
        if f"[{row.get('evidence_level')}: {row.get('paper_id')}]" not in report
    ]
    if not missing_markers:
        return report

    lines = [report.rstrip(), "", "## 证据索引"]
    for row in missing_markers:
        lines.append(
            f"- {row.get('title', '未提供')} "
            f"[{row.get('evidence_level')}: {row.get('paper_id')}]"
        )
    return "\n".join(lines)


def _append_reference_list(report: str, literature_matrix: list[dict]) -> str:
    reference_lines = _reference_lines(literature_matrix)
    if not reference_lines:
        return report

    if "## 8. 参考文献" in report:
        missing = [
            line
            for line in reference_lines
            if _paper_id_from_reference(line) not in report
        ]
        if not missing:
            return report
        return "\n".join([report.rstrip(), *missing])

    return "\n".join(
        [
            report.rstrip(),
            "",
            "## 8. 参考文献",
            *reference_lines,
        ]
    )


def _protect_abstract_only_language(report: str, literature_matrix: list[dict]) -> str:
    if any(row.get("evidence_level") == "abstract_only" for row in literature_matrix):
        return report.replace("深度实验分析", "摘要级趋势分析")
    return report


def _build_writing_context(literature_matrix: list[dict]) -> dict:
    evidence_counts = Counter(row.get("evidence_level", "unknown") for row in literature_matrix)
    return {
        "paper_count": len(literature_matrix),
        "evidence_counts": dict(evidence_counts),
        "research_tasks": _unique_values(literature_matrix, "task"),
        "method_routes": _unique_values(literature_matrix, "method"),
        "datasets": _unique_values(literature_matrix, "dataset"),
        "metrics": _unique_values(literature_matrix, "metrics"),
        "common_limitations": _unique_values(literature_matrix, "limitations"),
        "comparison_dimensions": [
            "研究任务",
            "方法路线",
            "数据集",
            "评价指标",
            "主要发现",
            "局限性",
            "证据等级",
        ],
        "reference_entries": _reference_lines(literature_matrix),
    }


def _unique_values(rows: list[dict], key: str, limit: int = 10) -> list[str]:
    values = []
    seen = set()
    for row in rows:
        value = str(row.get(key) or "").strip()
        if not value or value == "未提供":
            continue
        normalized = value.lower()
        if normalized not in seen:
            values.append(value)
            seen.add(normalized)
        if len(values) >= limit:
            break
    return values


def _reference_lines(literature_matrix: list[dict]) -> list[str]:
    lines = []
    seen = set()
    for index, row in enumerate(literature_matrix, start=1):
        paper_id = row.get("paper_id", "")
        if not paper_id or paper_id in seen:
            continue
        seen.add(paper_id)
        title = row.get("title") or "未提供"
        year = row.get("year") or "未提供"
        source = row.get("source") or "未提供"
        level = row.get("evidence_level") or "unknown"
        lines.append(
            f"{index}. {title}. {year}. {source}. "
            f"[{level}: {paper_id}]"
        )
    return lines


def _paper_id_from_reference(reference: str) -> str:
    if ":" not in reference or "]" not in reference:
        return reference
    return reference.rsplit(":", 1)[-1].rstrip("]").strip()


def _archive_critic_result(state: AgentState) -> list[dict]:
    history = [dict(item) for item in state.get("critic_history", [])]
    reflection = state.get("reflection_result", {})
    if not reflection:
        return history
    history.append(
        {
            "review_round": len(history) + 1,
            "critic_mode": state.get("critic_mode", ""),
            "result": dict(reflection),
        }
    )
    return history


def writer_agent_node(state: AgentState) -> AgentState:
    literature_matrix = state.get("literature_matrix", [])
    if not literature_matrix:
        return {
            "current_step": "writing_failed",
            "active_agent": "writer_agent",
            "next_node": "final_report",
            "error": "literature_matrix 为空，不能生成综述正文。",
        }

    config_state = require_config(
        state=state,
        required_env_vars=["LLM_API_KEY"],
        current_node="writer_agent",
        resume_node="writer_agent",
    )
    if config_state.get("config_required"):
        return {
            **config_state,
            "draft_outline": "",
            "draft_report": "",
            "config_message": (
                "Writer Agent 需要调用 LLM 生成综述大纲和正文，"
                "但当前未检测到 LLM_API_KEY。请在 .env 中配置后继续。"
            ),
        }

    prompt = build_writer_prompt(
        research_topic=state.get("research_topic", ""),
        literature_matrix=literature_matrix,
        evidence_levels=state.get("evidence_levels", {}),
        writing_context=_build_writing_context(literature_matrix),
        user_requirements=state.get("user_requirements"),
        evidence_cards=state.get("evidence_cards", []),
        section_evidence=state.get("section_evidence", []),
        revision_context={
            "critic_result": state.get("reflection_result", {}),
            "revision_suggestions": state.get("revision_suggestions", []),
            "previous_draft": state.get("draft_report", ""),
        }
        if state.get("revision_suggestions")
        else {},
    )
    try:
        raw_draft = _call_llm_for_draft(prompt)
    except Exception as exc:
        return {
            "current_step": "writing_failed",
            "active_agent": "writer_agent",
            "next_node": "final_report",
            "error": f"Writer Agent 调用 LLM 失败：{exc}",
        }

    draft_outline = str(raw_draft.get("draft_outline") or "").strip()
    draft_report = str(raw_draft.get("draft_report") or "").strip()
    if not draft_outline or not draft_report:
        return {
            "current_step": "writing_failed",
            "active_agent": "writer_agent",
            "next_node": "final_report",
            "error": "Writer Agent 未返回 draft_outline 或 draft_report。",
        }

    draft_report = _append_evidence_index(draft_report, literature_matrix)
    draft_report = _append_reference_list(draft_report, literature_matrix)
    draft_report = _protect_abstract_only_language(draft_report, literature_matrix)
    return {
        "api_key_status": config_state.get("api_key_status", {}),
        "draft_outline": draft_outline,
        "draft_report": draft_report,
        "critic_history": _archive_critic_result(state),
        "reflection_result": {},
        "revision_suggestions": [],
        "critic_mode": "",
        "current_step": "writing",
        "active_agent": "writer_agent",
        "next_node": "critic_agent",
    }
