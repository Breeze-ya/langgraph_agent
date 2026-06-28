from app.agents.reading_agent import reading_agent_node


def test_reading_agent_requires_llm_api_key(monkeypatch):
    monkeypatch.setenv("APP_DISABLE_DOTENV", "1")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    state = reading_agent_node({"selected_papers": [], "evidence_levels": {}})

    assert state["config_required"] is True
    assert state["next_node"] == "human_config_review"
    assert state["resume_node"] == "reading_agent"
    assert state["paper_notes"] == {}


def test_full_text_paper_generates_complete_note_with_real_llm():
    state = reading_agent_node(
        {
            "selected_papers": [
                {
                    "paper_id": "paper_full",
                    "title": "Full Text Paper",
                    "pdf_url": "https://example.org/a.pdf",
                }
            ],
            "evidence_levels": {"paper_full": "full_text"},
            "parsed_papers": {
                "paper_full": (
                    "This paper studies RAG evaluation. "
                    "Research problem: evaluating retrieval augmented generation. "
                    "Method: benchmark analysis. Dataset: RAGBench. "
                    "Metrics: faithfulness and answer relevance. "
                    "Main finding: evaluation needs retrieval and generation metrics. "
                    "Limitation: only a small benchmark is discussed."
                )
            },
        }
    )

    note = state["paper_notes"]["paper_full"]
    assert note["paper_id"] == "paper_full"
    assert note["evidence_level"] == "full_text"
    for key in [
        "research_problem",
        "method",
        "dataset",
        "metrics",
        "main_findings",
        "limitations",
    ]:
        assert note[key]
    assert state["next_node"] == "literature_matrix"


def test_abstract_only_paper_does_not_generate_over_detailed_fields_with_real_llm():
    state = reading_agent_node(
        {
            "selected_papers": [
                {
                    "paper_id": "paper_abs",
                    "title": "Abstract Paper",
                    "abstract": "This paper discusses evaluation directions for RAG systems.",
                }
            ],
            "evidence_levels": {"paper_abs": "abstract_only"},
        }
    )

    note = state["paper_notes"]["paper_abs"]
    assert note["paper_id"] == "paper_abs"
    assert note["evidence_level"] == "abstract_only"
    assert note["dataset"] == "摘要未提供"
    assert note["metrics"] == "摘要未提供"
    assert note["limitations"] == "摘要未提供"


def test_metadata_only_paper_does_not_enter_reading_agent():
    state = reading_agent_node(
        {
            "selected_papers": [{"paper_id": "paper_meta", "title": "Only Metadata"}],
            "evidence_levels": {"paper_meta": "metadata_only"},
        }
    )

    assert state["paper_notes"] == {}
    assert state["reading_notes"] == []


def test_missing_text_records_warning_without_crashing():
    state = reading_agent_node(
        {
            "selected_papers": [{"paper_id": "paper_empty", "title": "Empty"}],
            "evidence_levels": {"paper_empty": "full_text"},
        }
    )

    assert state["paper_notes"] == {}
    assert "paper_empty 缺少 parsed_text 和 abstract" in state["reading_warnings"][0]
