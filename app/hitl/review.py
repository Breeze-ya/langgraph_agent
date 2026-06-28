from app.graph.state import AgentState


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

    if not action:
        return {
            "current_step": "human_review",
            "active_agent": "human_review",
            "requires_user_action": True,
            "next_node": "end",
        }

    if action == "approve":
        next_node = {
            "selected_papers": "reading_agent",
            "literature_matrix": "writer_agent",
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
                "abstract_summaries": {},
                "paper_notes": {},
                "reading_notes": [],
                "literature_matrix": [],
                "draft_outline": "",
                "draft_report": "",
                "reflection_result": {},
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
            "literature_matrix": "writer_agent",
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
        "current_step": "config_required",
        "active_agent": "human_config_review",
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
            "writer_agent",
            {
                "literature_matrix": remaining_matrix,
                "selected_papers": remaining_papers,
                "reading_notes": remaining_notes,
                "paper_notes": remaining_paper_notes,
                "evidence_levels": remaining_evidence_levels,
                "parsed_papers": remaining_parsed_papers,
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
