from app.graph.context_builders import (
    build_query_planner_context,
    build_reading_context,
    build_reflection_context,
    build_search_context,
    build_writer_context,
)
from app.graph import nodes


def _large_state() -> dict:
    return {
        "research_topic": "RAG evaluation",
        "human_feedback": "重点关注忠实性",
        "conversation_summary": {"research_topic": "RAG evaluation"},
        "search_queries": ["RAG benchmark"],
        "next_tools": ["arxiv_search_tool"],
        "max_papers": 20,
        "selected_papers": [{"paper_id": "paper-1"}],
        "evidence_levels": {"paper-1": "full_text"},
        "parsed_papers": {"paper-1": "full text"},
        "reading_notes": [{"paper_id": "paper-1"}],
        "literature_matrix": [{"paper_id": "paper-1"}],
        "evidence_cards": [{"paper_id": "paper-1", "snippet": "evidence"}],
        "section_evidence": [{"section": "方法对比"}],
        "draft_report": "# Report",
        "reflection_result": {"pass": False},
        "irrelevant_debug_payload": "x" * 10000,
    }


def test_search_context_excludes_large_downstream_fields():
    context = build_search_context(_large_state())

    assert "draft_report" not in context
    assert "literature_matrix" not in context
    assert "parsed_papers" not in context
    assert context["search_queries"] == ["RAG benchmark"]


def test_writer_context_contains_required_evidence_fields():
    context = build_writer_context(_large_state())

    for field in (
        "research_topic",
        "selected_papers",
        "evidence_levels",
        "reading_notes",
        "literature_matrix",
        "evidence_cards",
        "section_evidence",
    ):
        assert field in context
    assert "parsed_papers" not in context
    assert "irrelevant_debug_payload" not in context


def test_other_agent_contexts_are_minimal():
    state = _large_state()

    assert "draft_report" not in build_query_planner_context(state)
    assert "literature_matrix" not in build_reading_context(state)
    assert set(build_reflection_context(state)) <= {
        "research_topic",
        "draft_report",
        "literature_matrix",
        "evidence_cards",
        "section_evidence",
        "human_feedback",
    }


def test_writer_node_passes_built_context_instead_of_full_state(monkeypatch):
    captured = {}

    def fake_writer(context):
        captured.update(context)
        return {
            "draft_outline": "# Outline",
            "draft_report": "# Report",
            "current_step": "writing",
            "active_agent": "writer_agent",
            "next_node": "critic_agent",
        }

    monkeypatch.setattr(nodes, "writer_agent_node", fake_writer)
    result = nodes.writer_node(_large_state())

    assert result["draft_report"] == "# Report"
    assert "irrelevant_debug_payload" not in captured
    assert "parsed_papers" not in captured
