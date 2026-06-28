from typing import Any, Dict, List, TypedDict


class AgentState(TypedDict, total=False):
    run_id: str
    messages: List[dict]
    research_topic: str
    user_keywords: List[str]
    year_range: Dict[str, int]
    max_papers: int
    memory_context: str
    search_plan: List[str]
    search_queries: List[str]
    search_sources: List[str]
    next_tools: List[str]
    tool_outputs: List[Dict[str, Any]]
    paper_candidates: List[Dict[str, Any]]
    ranked_papers: List[Dict[str, Any]]
    selected_papers: List[Dict[str, Any]]
    evidence_levels: Dict[str, str]
    metadata_only_papers: List[Dict[str, Any]]
    parsed_papers: Dict[str, str]
    abstract_summaries: Dict[str, str]
    paper_notes: Dict[str, Dict[str, Any]]
    reading_notes: List[Dict[str, Any]]
    reading_warnings: List[str]
    fulltext_required_papers: List[Dict[str, Any]]
    abandoned_paper_ids: List[str]
    literature_matrix: List[Dict[str, Any]]
    user_requirements: str
    draft_outline: str
    draft_report: str
    reflection_result: Dict[str, Any]
    revision_suggestions: List[str]
    final_report: str
    review_type: str
    review_message: str
    review_items: List[Any]
    edited_review_items: List[Any]
    allowed_actions: List[str]
    review_status: str
    human_action: str
    human_feedback: str
    uploaded_pdf_paths: List[str]
    uploaded_pdfs: List[Dict[str, str]]
    latest_checkpoint_id: str
    checkpoint_ids: List[str]
    restored_from_checkpoint: str
    forked_from_checkpoint: str
    current_step: str
    next_node: str
    active_agent: str
    error: str

    api_key_status: Dict[str, bool]
    missing_api_keys: List[str]
    requires_user_action: bool
    config_required: bool
    config_message: str
    resume_node: str
