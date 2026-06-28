from app.agents.query_planner_agent import query_planner_agent_node


def test_query_planner_requires_llm_api_key(monkeypatch):
    monkeypatch.setenv("APP_DISABLE_DOTENV", "1")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    state = query_planner_agent_node({"research_topic": "RAG 评估方法"})

    assert state["config_required"] is True
    assert state["next_node"] == "human_config_review"
    assert state["resume_node"] == "query_planner_agent"
    assert state["missing_api_keys"] == ["LLM_API_KEY"]
    assert state["search_queries"] == []


def test_query_planner_generates_structured_queries_with_real_llm():
    state = query_planner_agent_node(
        {
            "research_topic": "RAG 评估方法",
            "user_keywords": ["faithfulness", "context precision"],
            "year_range": {"start": 2021, "end": 2026},
            "max_papers": 20,
        }
    )

    joined_queries = " ".join(state["search_queries"]).lower()
    assert state["current_step"] == "query_planning"
    assert state["active_agent"] == "query_planner_agent"
    assert state["next_node"] == "tool_router"
    assert len(state["search_queries"]) >= 3
    assert len(state["search_queries"]) <= 8
    assert "retrieval" in joined_queries or "rag" in joined_queries
    assert "evaluation" in joined_queries or "评估" in joined_queries


def test_query_planner_can_resume_from_config_required_with_real_llm(monkeypatch):
    monkeypatch.setenv("APP_DISABLE_DOTENV", "1")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    paused_state = query_planner_agent_node({"research_topic": "RAG 评估方法"})
    assert paused_state["resume_node"] == "query_planner_agent"

    monkeypatch.delenv("APP_DISABLE_DOTENV", raising=False)
    resumed_state = query_planner_agent_node(
        {**paused_state, "research_topic": "RAG 评估方法"}
    )

    assert resumed_state["next_node"] == "tool_router"
    assert resumed_state["search_queries"]
    assert resumed_state["api_key_status"]["LLM_API_KEY"] is True
