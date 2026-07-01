from app.graph.state import AgentState
from app.memory.long_term import save_memory_candidates


DEFAULT_ACTIONS = ["approve", "reject", "edit", "expand_search", "upload_pdf"]


def build_review_state(
    review_type: str,
    review_message: str,
    review_items: list,
    allowed_actions: list[str] | None = None,
    next_node: str = "human_review",
) -> AgentState:
    return {
        "review_type": review_type,
        "review_message": review_message,
        "review_items": review_items,
        "allowed_actions": allowed_actions or DEFAULT_ACTIONS,
        "review_status": None,
        "requires_user_action": True,
        "next_node": next_node,
    }


def apply_human_action(state: AgentState) -> AgentState:
    action = state.get("human_action")
    review_type = state.get("review_type")
    feedback = state.get("human_feedback", "")
    edited_items = state.get("edited_review_items")

    if review_type == "long_term_memory":
        return _apply_long_term_memory_action(state, action, edited_items, feedback)
    if review_type == "memory_reuse":
        return _apply_memory_reuse_action(state, action, feedback)

    if not action:
        return {
            "current_step": state.get("current_step") or "human_review",
            "active_agent": state.get("active_agent") or "human_review",
            "requires_user_action": True,
            "next_node": "end",
        }

    if action == "approve":
        next_node = {
            "selected_papers": "reading_agent",
            "literature_matrix": "evidence_synthesis",
            "draft_outline": "critic_agent",
            "final_report": "final_report",
        }.get(review_type, "reading_agent")
        selection_updates = _apply_edited_items(review_type, edited_items)
        selection_updates.pop("review_items", None)
        return {
            **_clear_review_fields(),
            **selection_updates,
            "review_status": "approved",
            "human_feedback": feedback,
            "human_action": "",
            "current_step": "human_review",
            "active_agent": "human_review",
            "next_node": next_node,
        }

    if action == "expand_search":
        memory_context = _append_feedback_context(
            state.get("memory_context", ""), feedback
        )
        return _action_result(
            "expand_search",
            feedback,
            "query_planner_agent",
            {
                "memory_context": memory_context,
                "search_plan": [],
                "search_queries": [],
                "next_tools": [],
                "tool_outputs": [],
                "paper_candidates": [],
                "ranked_papers": [],
                "selected_papers": [],
                "evidence_levels": {},
                "metadata_only_papers": [],
                "parsed_papers": {},
                "parsed_paper_pages": {},
                "abstract_summaries": {},
                "paper_notes": {},
                "reading_notes": [],
                "literature_matrix": [],
                "evidence_cards": [],
                "section_evidence": [],
                "draft_outline": "",
                "draft_report": "",
                "reflection_result": {},
                "critic_history": [],
                "final_report": "",
            },
        )

    if action == "upload_pdf":
        selection_updates = _apply_edited_items(review_type, edited_items)
        selection_updates.pop("review_items", None)
        return _action_result(
            "upload_pdf",
            feedback,
            "pdf_parse_tool",
            selection_updates,
        )

    if action == "reject":
        if review_type == "literature_matrix":
            return _reject_literature_matrix(state, edited_items, feedback)
        if review_type == "fulltext_required":
            return _reject_fulltext_required(state, edited_items, feedback)
        return _action_result("rejected", feedback, "supervisor_agent")

    if action == "edit":
        next_node = {
            "selected_papers": "reading_agent",
            "literature_matrix": "evidence_synthesis",
            "draft_outline": "critic_agent",
        }.get(review_type, "supervisor_agent")
        return {
            **_apply_edited_items(review_type, edited_items),
            **_clear_review_fields(),
            "review_status": "edited",
            "human_feedback": feedback,
            "human_action": "",
            "current_step": "human_review",
            "active_agent": "human_review",
            "next_node": next_node,
        }

    return _action_result("unknown_action", feedback, "supervisor_agent")


def apply_config_action(state: AgentState) -> AgentState:
    if state.get("human_action") == "config_done":
        return {
            "review_status": "config_done",
            "requires_user_action": False,
            "human_action": "",
            "current_step": "human_config_review",
            "active_agent": "human_config_review",
            "next_node": state.get("resume_node", "supervisor_agent"),
        }
    return {
        "current_step": state.get("current_step") or "config_required",
        "active_agent": state.get("active_agent") or "human_config_review",
        "requires_user_action": True,
        "next_node": "end",
    }


def _action_result(
    status: str,
    feedback: str,
    next_node: str,
    extra_updates: AgentState | None = None,
) -> AgentState:
    return {
        **_clear_review_fields(),
        **(extra_updates or {}),
        "review_status": status,
        "human_feedback": feedback,
        "human_action": "",
        "current_step": "human_review",
        "active_agent": "human_review",
        "next_node": next_node,
    }


def _apply_long_term_memory_action(
    state: AgentState,
    action: str | None,
    edited_items: list | None,
    feedback: str,
) -> AgentState:
    if not action:
        return {
            "current_step": state.get("current_step") or "memory_write",
            "active_agent": state.get("active_agent") or "memory_write_node",
            "requires_user_action": True,
            "next_node": "end",
        }

    candidates = edited_items if edited_items is not None else state.get("review_items", [])
    if action == "approve":
        try:
            save_result = save_memory_candidates(candidates)
        except Exception as exc:
            return {
                "memory_candidates": candidates,
                "memory_saved_count": 0,
                "memory_warnings": list(state.get("memory_warnings", []))
                + [f"长期记忆写入失败：{exc}"],
                "review_status": "memory_save_failed",
                "human_feedback": feedback,
                "human_action": "",
                "current_step": "memory_write_failed",
                "active_agent": "memory_write_node",
                "requires_user_action": True,
                "next_node": "end",
            }
        if isinstance(save_result, int):
            saved_count = save_result
            indexed_count = 0
            save_warnings = []
        else:
            saved_count = save_result.sqlite_saved_count
            indexed_count = save_result.chroma_indexed_count
            save_warnings = save_result.warnings
        return {
            **_clear_review_fields(),
            "memory_candidates": candidates,
            "memory_saved_count": saved_count,
            "memory_indexed_count": indexed_count,
            "memory_warnings": list(state.get("memory_warnings", [])) + save_warnings,
            "review_status": "memory_saved",
            "human_feedback": feedback,
            "human_action": "",
            "current_step": "memory_saved",
            "active_agent": "memory_write_node",
            "next_node": "end",
        }

    if action == "reject":
        return {
            **_clear_review_fields(),
            "memory_candidates": candidates,
            "memory_saved_count": 0,
            "review_status": "memory_rejected",
            "human_feedback": feedback,
            "human_action": "",
            "current_step": "memory_rejected",
            "active_agent": "memory_write_node",
            "next_node": "end",
        }

    return {
        "requires_user_action": True,
        "current_step": "memory_write",
        "active_agent": "memory_write_node",
        "next_node": "end",
    }


def _apply_memory_reuse_action(
    state: AgentState,
    action: str | None,
    feedback: str,
) -> AgentState:
    if not action:
        return {
            "current_step": "memory_reuse_review",
            "active_agent": "memory_read_node",
            "requires_user_action": True,
            "next_node": "end",
        }

    if action == "approve":
        return {
            **_clear_review_fields(),
            "memory_context": state.get("memory_context", ""),
            "memory_reuse_confirmed": True,
            "review_status": "memory_reuse_approved",
            "human_feedback": feedback,
            "human_action": "",
            "current_step": "memory_reuse_approved",
            "active_agent": "memory_read_node",
            "next_node": "supervisor_agent",
        }

    if action == "reject":
        return {
            **_clear_review_fields(),
            "memory_context": "",
            "memory_reuse_confirmed": False,
            "review_status": "memory_reuse_ignored",
            "human_feedback": feedback,
            "human_action": "",
            "current_step": "memory_reuse_ignored",
            "active_agent": "memory_read_node",
            "next_node": "supervisor_agent",
        }

    return {
        "current_step": "memory_reuse_review",
        "active_agent": "memory_read_node",
        "requires_user_action": True,
        "next_node": "end",
    }


def _clear_review_fields() -> AgentState:
    return {
        "review_type": "",
        "review_message": "",
        "review_items": [],
        "edited_review_items": [],
        "allowed_actions": [],
        "requires_user_action": False,
    }


def _append_feedback_context(existing_context: str, feedback: str) -> str:
    feedback = feedback.strip()
    if not feedback:
        return existing_context
    addition = f"用户要求扩展检索：{feedback}"
    if not existing_context:
        return addition
    return f"{existing_context}\n{addition}"


def _reject_literature_matrix(
    state: AgentState,
    rejected_items: list | None,
    feedback: str,
) -> AgentState:
    rejected_ids = {
        item.get("paper_id")
        for item in (rejected_items or state.get("review_items", []))
        if isinstance(item, dict) and item.get("paper_id")
    }
    if not rejected_ids:
        rejected_ids = {
            item.get("paper_id")
            for item in state.get("literature_matrix", [])
            if item.get("paper_id")
        }

    remaining_matrix = [
        row
        for row in state.get("literature_matrix", [])
        if row.get("paper_id") not in rejected_ids
    ]
    remaining_papers = [
        paper
        for paper in state.get("selected_papers", [])
        if paper.get("paper_id") not in rejected_ids
    ]
    remaining_notes = [
        note
        for note in state.get("reading_notes", [])
        if note.get("paper_id") not in rejected_ids
    ]
    remaining_paper_notes = {
        paper_id: note
        for paper_id, note in state.get("paper_notes", {}).items()
        if paper_id not in rejected_ids
    }
    remaining_evidence_levels = {
        paper_id: level
        for paper_id, level in state.get("evidence_levels", {}).items()
        if paper_id not in rejected_ids
    }
    remaining_parsed_papers = {
        paper_id: text
        for paper_id, text in state.get("parsed_papers", {}).items()
        if paper_id not in rejected_ids
    }

    if remaining_matrix:
        return _action_result(
            "rejected",
            feedback,
            "evidence_synthesis",
            {
                "literature_matrix": remaining_matrix,
                "selected_papers": remaining_papers,
                "reading_notes": remaining_notes,
                "paper_notes": remaining_paper_notes,
                "evidence_levels": remaining_evidence_levels,
                "parsed_papers": remaining_parsed_papers,
                "parsed_paper_pages": {
                    paper_id: pages
                    for paper_id, pages in state.get("parsed_paper_pages", {}).items()
                    if paper_id not in rejected_ids
                },
                "evidence_cards": [],
                "section_evidence": [],
                "rejected_paper_ids": sorted(rejected_ids),
            },
        )

    return _action_result(
        "rejected",
        feedback,
        "end",
        {
            "literature_matrix": [],
            "selected_papers": remaining_papers,
            "reading_notes": remaining_notes,
            "paper_notes": remaining_paper_notes,
            "evidence_levels": remaining_evidence_levels,
            "parsed_papers": remaining_parsed_papers,
            "rejected_paper_ids": sorted(rejected_ids),
            "final_report": "当前文献矩阵已全部剔除，没有可用于生成综述正文的文献。请扩展检索或上传新的 PDF 后继续。",
        },
    )


def _reject_fulltext_required(
    state: AgentState,
    rejected_items: list | None,
    feedback: str,
) -> AgentState:
    rejected_ids = {
        item.get("paper_id")
        for item in (rejected_items or state.get("review_items", []))
        if isinstance(item, dict) and item.get("paper_id")
    }
    remaining_papers = [
        paper
        for paper in state.get("selected_papers", [])
        if paper.get("paper_id") not in rejected_ids
    ]
    remaining_evidence_levels = {
        paper_id: level
        for paper_id, level in state.get("evidence_levels", {}).items()
        if paper_id not in rejected_ids
    }
    return _action_result(
        "fulltext_rejected",
        feedback,
        "reading_agent" if remaining_papers else "end",
        {
            "selected_papers": remaining_papers,
            "evidence_levels": remaining_evidence_levels,
            "fulltext_required_papers": [],
            "abandoned_paper_ids": sorted(rejected_ids),
            "final_report": ""
            if remaining_papers
            else "无法获取全文的论文已全部放弃，当前没有剩余论文可继续生成综述。",
        },
    )


def _apply_edited_items(review_type: str | None, edited_items: list | None) -> AgentState:
    if edited_items is None:
        return {}

    if review_type == "selected_papers":
        return {
            "selected_papers": edited_items,
            "review_items": edited_items,
            "evidence_levels": {
                item.get("paper_id"): item.get("evidence_level")
                for item in edited_items
                if item.get("paper_id") and item.get("evidence_level")
            },
        }

    if review_type == "literature_matrix":
        return {
            "literature_matrix": edited_items,
            "review_items": edited_items,
        }

    if review_type == "draft_outline":
        outline = "\n".join(
            str(item.get("draft_outline", item)) if isinstance(item, dict) else str(item)
            for item in edited_items
        )
        return {
            "draft_outline": outline,
            "review_items": edited_items,
        }

    return {"review_items": edited_items}
