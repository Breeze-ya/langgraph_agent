from app.graph.state import AgentState


DEFAULT_SEARCH_SOURCES = ["arxiv"]


def _normalize_sources(search_sources: list[str] | None) -> list[str]:
    # 兼容旧 checkpoint 中的 search_sources，但不再允许改变候选论文来源。
    _ = search_sources
    return list(DEFAULT_SEARCH_SOURCES)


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

    _normalize_sources(state.get("search_sources"))
    next_tools = []
    if state.get("use_zotero_mcp"):
        next_tools.append("zotero_mcp_search_tool")
    next_tools.extend(["arxiv_search_tool", "openalex_metadata_tool"])

    if any(paper.get("doi") for paper in state.get("paper_candidates", [])):
        next_tools.append("unpaywall_access_tool")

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
