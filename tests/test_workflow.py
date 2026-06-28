from app.graph.nodes import literature_search_node
from app.graph.workflow import continue_workflow_from_state, run_workflow
from app.config.env import load_env_file
from app.tools.schemas import ToolResult


def test_workflow_pauses_when_query_planner_config_is_missing(monkeypatch):
    monkeypatch.setenv("APP_DISABLE_DOTENV", "1")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    state = run_workflow("RAG evaluation")

    assert state["research_topic"] == "RAG evaluation"
    assert state["config_required"] is True
    assert state["current_step"] == "config_required"
    assert state["resume_node"] == "query_planner_agent"
    assert state["search_queries"] == []


def test_workflow_pauses_for_selected_papers_review():
    load_env_file(".env", override=True)
    state = run_workflow("RAG evaluation")

    assert "error" not in state, state.get("error")
    assert state["requires_user_action"] is True
    assert state["review_type"] == "selected_papers"
    assert state["current_step"] == "human_review"
    assert state["checkpoint_ids"]


def test_workflow_can_continue_after_human_approve():
    load_env_file(".env", override=True)
    state = run_workflow("RAG evaluation")
    assert state["review_type"] == "selected_papers", state.get("error")
    approved = continue_workflow_from_state(
        state,
        start_node="human_review",
        state_updates={"human_action": "approve", "human_feedback": "同意核心论文"},
    )

    assert approved["requires_user_action"] is True
    assert approved["review_type"] in {"literature_matrix", "fulltext_required"}
    if approved["review_type"] == "literature_matrix":
        assert approved["reading_notes"]
        assert approved["literature_matrix"]
    else:
        assert approved["fulltext_required_papers"]


def test_literature_search_openalex_missing_key_pauses(monkeypatch):
    monkeypatch.setenv("APP_DISABLE_DOTENV", "1")
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)

    state = literature_search_node(
        {
            "search_queries": ["retrieval augmented generation evaluation"],
            "next_tools": ["openalex_search_tool"],
        }
    )

    assert state["config_required"] is True
    assert state["next_node"] == "human_config_review"
    assert state["resume_node"] == "literature_search_tool"
    assert state["missing_api_keys"] == ["OPENALEX_API_KEY"]


def test_literature_search_enriches_missing_pdf_url_with_unpaywall(monkeypatch):
    def fake_arxiv(query, max_results):
        return ToolResult(
            tool_name="arxiv_search_tool",
            status="success",
            result=[
                {
                    "paper_id": "paper_with_doi",
                    "title": "Paper With DOI",
                    "authors": [],
                    "year": 2024,
                    "abstract": "Abstract.",
                    "doi": "10.1000/test",
                    "source": "test",
                    "url": "https://example.org/work",
                    "pdf_url": None,
                    "citation_count": 0,
                    "fulltext_available": False,
                    "evidence_level": "abstract_only",
                }
            ],
            metadata={"query": query},
        )

    def fake_unpaywall(doi):
        return ToolResult(
            tool_name="unpaywall_tool",
            status="success",
            result={
                "doi": doi,
                "is_oa": True,
                "pdf_url": "https://example.org/fulltext.pdf",
                "landing_page_url": "https://example.org/article",
            },
            metadata={"doi": doi},
        )

    monkeypatch.setattr("app.graph.nodes.search_arxiv", fake_arxiv)
    monkeypatch.setattr("app.graph.nodes.find_unpaywall_fulltext", fake_unpaywall)

    state = literature_search_node(
        {
            "search_queries": ["test query"],
            "next_tools": ["arxiv_search_tool"],
        }
    )

    paper = state["paper_candidates"][0]
    assert paper["pdf_url"] == "https://example.org/fulltext.pdf"
    assert paper["fulltext_available"] is True
    assert paper["evidence_level"] == "full_text"
    assert any(output["tool_name"] == "unpaywall_tool" for output in state["tool_outputs"])


def test_literature_search_pauses_when_unpaywall_config_missing(monkeypatch):
    def fake_arxiv(query, max_results):
        return ToolResult(
            tool_name="arxiv_search_tool",
            status="success",
            result=[
                {
                    "paper_id": "paper_with_doi",
                    "title": "Paper With DOI",
                    "authors": [],
                    "year": 2024,
                    "abstract": "Abstract.",
                    "doi": "10.1000/test",
                    "source": "test",
                    "url": "https://example.org/work",
                    "pdf_url": None,
                    "citation_count": 0,
                    "fulltext_available": False,
                    "evidence_level": "abstract_only",
                }
            ],
            metadata={"query": query},
        )

    def fake_unpaywall(doi):
        return ToolResult(
            tool_name="unpaywall_tool",
            status="failed",
            result={},
            error="missing env",
            metadata={
                "error_type": "config_required",
                "missing_env_vars": ["UNPAYWALL_EMAIL"],
            },
        )

    monkeypatch.setattr("app.graph.nodes.search_arxiv", fake_arxiv)
    monkeypatch.setattr("app.graph.nodes.find_unpaywall_fulltext", fake_unpaywall)

    state = literature_search_node(
        {
            "search_queries": ["test query"],
            "next_tools": ["arxiv_search_tool"],
        }
    )

    assert state["config_required"] is True
    assert state["next_node"] == "human_config_review"
    assert state["missing_api_keys"] == ["UNPAYWALL_EMAIL"]
