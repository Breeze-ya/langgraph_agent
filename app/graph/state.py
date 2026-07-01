from typing import Any, Dict, List, TypedDict


class AgentState(TypedDict, total=False):
    run_id: str
    messages: List[dict]
    research_topic: str
    ablation_variant: str
    ablation_config: Dict[str, Any]
    user_keywords: List[str]
    year_range: Dict[str, int]
    max_papers: int
    use_zotero_mcp: bool
    memory_context: str
    memory_matches: List[Dict[str, Any]]
    memory_reuse_confirmed: bool
    memory_candidates: List[Dict[str, Any]]
    memory_saved_count: int
    memory_indexed_count: int
    memory_semantic_match_count: int
    memory_warnings: List[str]
    citation_style: str
    conversation_summary: Dict[str, Any]
    search_plan: List[str]
    search_queries: List[str]
    search_sources: List[str]
    next_tools: List[str]
    tool_outputs: List[Dict[str, Any]]
    tool_results: List[Dict[str, Any]]
    search_warnings: List[str]
    context_compression_log: List[Dict[str, Any]]
    paper_candidates: List[Dict[str, Any]]
    ranked_papers: List[Dict[str, Any]]
    selected_papers: List[Dict[str, Any]]
    evidence_levels: Dict[str, str]
    metadata_only_papers: List[Dict[str, Any]]
    parsed_papers: Dict[str, str]
    parsed_paper_pages: Dict[str, List[Dict[str, Any]]]
    abstract_summaries: Dict[str, str]
    paper_notes: Dict[str, Dict[str, Any]]
    reading_notes: List[Dict[str, Any]]
    reading_warnings: List[str]
    fulltext_required_papers: List[Dict[str, Any]]
    abandoned_paper_ids: List[str]
    literature_matrix: List[Dict[str, Any]]
    evidence_cards: List[Dict[str, Any]]
    section_evidence: List[Dict[str, Any]]
    user_requirements: str
    draft_outline: str
    draft_report: str
    reflection_result: Dict[str, Any]
    critic_history: List[Dict[str, Any]]
    revision_suggestions: List[str]
    critic_mode: str
    final_report: str
    evaluation_result: Dict[str, Any]
    evaluation_status: str
    evaluation_version: str
    evaluation_warnings: List[str]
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
    checkpoint: Dict[str, Any]
    node_timings: List[Dict[str, Any]]
    llm_usage: List[Dict[str, Any]]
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
