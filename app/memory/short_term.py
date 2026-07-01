from copy import deepcopy
from typing import Any

from app.graph.state import AgentState


SHORT_MEMORY_FIELDS = (
    "messages",
    "research_topic",
    "search_queries",
    "search_plan",
    "active_agent",
    "current_step",
    "paper_candidates",
    "selected_papers",
    "evidence_levels",
    "literature_matrix",
    "human_feedback",
    "conversation_summary",
)

LIST_FIELDS = {
    "messages",
    "search_queries",
    "search_plan",
    "paper_candidates",
    "selected_papers",
    "literature_matrix",
}

DICT_FIELDS = {"evidence_levels", "conversation_summary"}

SELECTION_CHANGE_ACTIONS = {
    "approve",
    "edit",
    "expand_search",
    "reject",
    "upload_pdf",
}

SELECTION_CHANGE_STATUSES = {
    "approved",
    "edited",
    "expand_search",
    "rejected",
    "fulltext_rejected",
    "upload_pdf",
}


def build_short_memory_view(state: AgentState) -> dict[str, Any]:
    """返回前端可直接展示的当前任务短期记忆。"""
    view: dict[str, Any] = {}
    for field in SHORT_MEMORY_FIELDS:
        if field in LIST_FIELDS:
            value = state.get(field, [])
        elif field in DICT_FIELDS:
            value = state.get(field, {})
        else:
            value = state.get(field, "")
        view[field] = deepcopy(value)

    view["evidence_card_count"] = len(state.get("evidence_cards", []))
    view["conversation_summary"] = _build_conversation_summary(view)
    return view


def merge_short_term_memory(
    state: AgentState,
    updates: AgentState | dict[str, Any] | None = None,
) -> AgentState:
    """合并节点结果，并保护多轮任务中的核心论文选择。"""
    updates = dict(updates or {})
    merged: AgentState = {**state, **updates}

    if _should_preserve_selected_papers(state, updates):
        merged["selected_papers"] = deepcopy(state.get("selected_papers", []))

    merged["conversation_summary"] = _build_conversation_summary(merged)
    return merged


def _should_preserve_selected_papers(
    state: AgentState,
    updates: dict[str, Any],
) -> bool:
    previous = state.get("selected_papers", [])
    if not previous or "selected_papers" not in updates:
        return False

    updated = updates.get("selected_papers") or []
    if _selection_change_is_explicit(state, updates):
        return False

    return _paper_ids(previous) != _paper_ids(updated)


def _selection_change_is_explicit(
    state: AgentState,
    updates: dict[str, Any],
) -> bool:
    action = str(state.get("human_action") or updates.get("human_action") or "")
    status = str(updates.get("review_status") or "")
    return action in SELECTION_CHANGE_ACTIONS or status in SELECTION_CHANGE_STATUSES


def _paper_ids(papers: list[dict]) -> list[str]:
    return [str(paper.get("paper_id") or "") for paper in papers]


def _build_conversation_summary(state: dict[str, Any]) -> dict[str, Any]:
    existing = state.get("conversation_summary")
    summary = deepcopy(existing) if isinstance(existing, dict) else {}
    if existing and not isinstance(existing, dict):
        summary["legacy_summary"] = str(existing)

    topic = str(state.get("research_topic") or "未设置")
    current_step = str(state.get("current_step") or "未开始")
    active_agent = str(state.get("active_agent") or "未分配")
    search_queries = list(state.get("search_queries") or [])
    selected_papers = list(state.get("selected_papers") or [])
    evidence_count = int(
        state.get("evidence_card_count", len(state.get("evidence_cards") or []))
    )
    feedback = str(state.get("human_feedback") or "").strip()
    completed_steps = list(summary.get("completed_steps", []))
    if current_step not in {"", "未开始"} and current_step not in completed_steps:
        completed_steps.append(current_step)
    next_node = str(state.get("next_node") or "")
    unfinished_tasks = [] if next_node in {"", "end"} else [next_node]

    summary.update(
        {
            "research_topic": topic,
            "search_queries": search_queries,
            "selected_papers_overview": [
                {
                    "paper_id": paper.get("paper_id"),
                    "title": paper.get("title"),
                    "evidence_level": state.get("evidence_levels", {}).get(
                        paper.get("paper_id"), paper.get("evidence_level")
                    ),
                }
                for paper in selected_papers
                if isinstance(paper, dict)
            ],
            "evidence_levels_overview": dict(state.get("evidence_levels") or {}),
            "user_feedback_summary": feedback,
            "completed_steps": completed_steps,
            "unfinished_tasks": unfinished_tasks,
            "important_constraints": list(summary.get("important_constraints", [])),
            "current_step": current_step,
            "active_agent": active_agent,
            "counts": {
                "messages": len(state.get("messages") or []),
                "paper_candidates": len(state.get("paper_candidates") or []),
                "selected_papers": len(selected_papers),
                "literature_matrix": len(state.get("literature_matrix") or []),
                "evidence_cards": evidence_count,
            },
        }
    )
    return summary
