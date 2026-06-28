from app.tools.tool_router import route_tools


def test_tool_router_returns_query_planner_when_search_queries_empty():
    state = route_tools({"search_queries": []})

    assert state["next_tools"] == []
    assert state["next_node"] == "query_planner_agent"
    assert "不能进入 Literature Search Tool Node" in state["error"]


def test_tool_router_defaults_to_arxiv_and_openalex_search_tools():
    state = route_tools(
        {"search_queries": ["retrieval augmented generation evaluation"]}
    )

    assert state["next_tools"] == ["arxiv_search_tool", "openalex_search_tool"]
    assert state["current_step"] == "tool_routing"
    assert state["next_node"] == "literature_search_tool"


def test_tool_router_includes_openalex_when_requested():
    state = route_tools(
        {
            "search_queries": ["retrieval augmented generation evaluation"],
            "search_sources": ["arxiv", "openalex"],
        }
    )

    assert state["next_tools"] == ["arxiv_search_tool", "openalex_search_tool"]


def test_tool_router_blocks_literature_search_without_queries():
    state = route_tools({"search_sources": ["arxiv", "openalex"]})

    assert state["next_node"] != "literature_search_tool"
    assert state["next_tools"] == []
