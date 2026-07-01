from copy import deepcopy

from app.graph.state import AgentState


def build_supervisor_context(state: AgentState) -> dict:
    return _pick(state, "research_topic", "memory_context", "messages")


def build_query_planner_context(state: AgentState) -> dict:
    return _pick(
        state,
        "research_topic",
        "user_keywords",
        "year_range",
        "max_papers",
        "human_feedback",
        "memory_context",
        "conversation_summary",
        "messages",
    )


def build_search_context(state: AgentState) -> dict:
    return _pick(
        state,
        "research_topic",
        "search_queries",
        "next_tools",
        "max_papers",
        "use_zotero_mcp",
    )


def build_filter_context(state: AgentState) -> dict:
    return _pick(
        state,
        "research_topic",
        "search_queries",
        "paper_candidates",
        "evidence_levels",
    )


def build_reading_context(state: AgentState) -> dict:
    return _pick(
        state,
        "research_topic",
        "selected_papers",
        "evidence_levels",
        "parsed_papers",
        "parsed_paper_pages",
        "abstract_summaries",
        "reading_warnings",
        "conversation_summary",
    )


def build_writer_context(state: AgentState) -> dict:
    return _pick(
        state,
        "research_topic",
        "selected_papers",
        "evidence_levels",
        "reading_notes",
        "paper_notes",
        "literature_matrix",
        "evidence_cards",
        "section_evidence",
        "conversation_summary",
        "human_feedback",
        "user_requirements",
        "draft_report",
        "reflection_result",
        "revision_suggestions",
        "critic_history",
        "critic_mode",
    )


def build_reflection_context(state: AgentState) -> dict:
    return _pick(
        state,
        "research_topic",
        "draft_report",
        "literature_matrix",
        "evidence_cards",
        "section_evidence",
        "human_feedback",
    )


def build_memory_write_context(state: AgentState) -> dict:
    return _pick(
        state,
        "research_topic",
        "selected_papers",
        "evidence_levels",
        "reading_notes",
        "literature_matrix",
        "draft_report",
        "final_report",
        "draft_outline",
        "reflection_result",
        "human_feedback",
        "conversation_summary",
        "memory_context",
        "year_range",
        "user_keywords",
        "search_queries",
        "citation_style",
        "error",
    )


def _pick(state: AgentState, *fields: str) -> dict:
    return {field: deepcopy(state.get(field)) for field in fields if field in state}
