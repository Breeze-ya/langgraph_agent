from app.graph.state import AgentState


DEFAULT_SEARCH_SOURCES = ["arxiv", "openalex"]
SEARCH_TOOL_MAP = {
    "arxiv": "arxiv_search_tool",
    "openalex": "openalex_search_tool",
}


def _normalize_sources(search_sources: list[str] | None) -> list[str]:
    sources = search_sources or DEFAULT_SEARCH_SOURCES
    normalized: list[str] = []
    for source in sources:
        value = str(source).strip().lower()
        if value and value not in normalized:
            normalized.append(value)
    return normalized


def route_tools(state: AgentState) -> AgentState:
    search_queries = [query for query in state.get("search_queries", []) if query]
    if not search_queries:
        return {
            "next_tools": [],
            "current_step": "tool_routing",
            "active_agent": "tool_router",
            "next_node": "query_planner_agent",
            "error": "缺少 search_queries，不能进入 Literature Search Tool Node。",
        }

    next_tools: list[str] = []
    for source in _normalize_sources(state.get("search_sources")):
        tool_name = SEARCH_TOOL_MAP.get(source)
        if tool_name and tool_name not in next_tools:
            next_tools.append(tool_name)

    if any(paper.get("doi") for paper in state.get("paper_candidates", [])):
        next_tools.append("unpaywall_tool")

    if any(paper.get("pdf_url") for paper in state.get("selected_papers", [])):
        next_tools.append("pdf_parse_tool")

    if state.get("draft_report"):
        next_tools.extend(["citation_format_tool", "report_write_tool"])

    return {
        "next_tools": next_tools,
        "current_step": "tool_routing",
        "active_agent": "tool_router",
        "next_node": "literature_search_tool",
    }
