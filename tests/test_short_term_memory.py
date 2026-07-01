from app.graph.nodes import input_node, supervisor_node
from app.hitl.review import apply_human_action
from app.memory.short_term import (
    SHORT_MEMORY_FIELDS,
    build_short_memory_view,
    merge_short_term_memory,
)


def _paper(paper_id: str) -> dict:
    return {"paper_id": paper_id, "title": f"Paper {paper_id}"}


def test_nodes_update_current_step_and_active_agent():
    input_state = input_node({"research_topic": "RAG evaluation"})
    supervisor_state = supervisor_node(input_state)

    assert input_state["current_step"] == "input_received"
    assert input_state["active_agent"] == "input_node"
    assert input_state["conversation_summary"]["current_step"] == "input_received"
    assert supervisor_state["current_step"] == "supervisor_planning"
    assert supervisor_state["active_agent"] == "supervisor_agent"


def test_human_feedback_is_recorded_in_short_term_state():
    updated = apply_human_action(
        {
            "review_type": "selected_papers",
            "human_action": "approve",
            "human_feedback": "保留这组核心论文",
        }
    )

    assert updated["human_feedback"] == "保留这组核心论文"


def test_selected_papers_are_not_replaced_by_unrelated_node_update():
    original = [_paper("paper-1"), _paper("paper-2")]
    merged = merge_short_term_memory(
        {"selected_papers": original},
        {
            "selected_papers": [],
            "current_step": "reading",
            "active_agent": "reading_agent",
        },
    )

    assert merged["selected_papers"] == original


def test_stale_review_status_does_not_authorize_later_selection_change():
    original = [_paper("paper-1")]
    merged = merge_short_term_memory(
        {"selected_papers": original, "review_status": "approved"},
        {"selected_papers": [], "current_step": "reading"},
    )

    assert merged["selected_papers"] == original


def test_explicit_edit_or_expand_search_can_change_selected_papers():
    original = [_paper("paper-1")]
    edited = merge_short_term_memory(
        {"selected_papers": original, "human_action": "edit"},
        {"selected_papers": [_paper("paper-2")]},
    )
    expanded = merge_short_term_memory(
        {"selected_papers": original, "human_action": "expand_search"},
        {"selected_papers": []},
    )

    assert edited["selected_papers"] == [_paper("paper-2")]
    assert expanded["selected_papers"] == []


def test_build_short_memory_view_returns_frontend_fields_and_summary():
    state = {
        "messages": [{"role": "user", "content": "RAG evaluation"}],
        "research_topic": "RAG evaluation",
        "search_queries": ["RAG benchmark"],
        "search_plan": ["检索基准论文"],
        "active_agent": "reading_agent",
        "current_step": "reading",
        "paper_candidates": [_paper("candidate-1")],
        "selected_papers": [_paper("paper-1")],
        "evidence_levels": {"paper-1": "full_text"},
        "literature_matrix": [{"paper_id": "paper-1"}],
        "human_feedback": "重点关注评估指标",
    }

    view = build_short_memory_view(state)

    assert set(view) == set(SHORT_MEMORY_FIELDS) | {"evidence_card_count"}
    assert view["selected_papers"] == state["selected_papers"]
    assert view["conversation_summary"]["current_step"] == "reading"
    assert view["conversation_summary"]["user_feedback_summary"] == "重点关注评估指标"
