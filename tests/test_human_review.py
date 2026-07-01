from app.graph.nodes import (
    deterministic_processing_node,
    evidence_grading_node,
    human_config_review_node,
    human_review_node,
)
from app.graph.workflow import continue_workflow_from_state


def test_selected_papers_after_evidence_enters_human_review():
    state = evidence_grading_node(
        {
            "selected_papers": [
                {
                    "paper_id": "paper_001",
                    "title": "RAG Evaluation",
                    "abstract": "RAG evaluation abstract.",
                }
            ]
        }
    )

    assert state["next_node"] == "human_review"
    assert state["review_type"] == "selected_papers"
    assert state["evidence_levels"]["paper_001"] == "abstract_only"


def test_waiting_review_keeps_last_business_agent_and_step():
    state = human_review_node(
        {
            "review_type": "selected_papers",
            "requires_user_action": True,
            "current_step": "evidence_grading",
            "active_agent": "evidence_grading_node",
        }
    )

    assert state["current_step"] == "evidence_grading"
    assert state["active_agent"] == "evidence_grading_node"
    assert state["next_node"] == "end"


def test_deterministic_processing_keeps_ranked_candidates_for_review_picker():
    state = deterministic_processing_node(
        {
            "search_queries": ["RAG evaluation"],
            "paper_candidates": [
                {
                    "paper_id": f"paper_{index}",
                    "title": f"RAG Evaluation Candidate {index}",
                    "authors": ["Alice"],
                    "year": 2024,
                    "abstract": "Retrieval augmented generation evaluation.",
                    "source": "test",
                    "citation_count": index,
                }
                for index in range(6)
            ],
        }
    )

    assert len(state["selected_papers"]) == 5
    assert len(state["ranked_papers"]) == 6


def test_approve_routes_to_reading_agent():
    state = human_review_node(
        {
            "review_type": "selected_papers",
            "human_action": "approve",
            "human_feedback": "通过",
            "review_items": [{"paper_id": "paper_001"}],
        }
    )

    assert state["review_status"] == "approved"
    assert state["next_node"] == "reading_agent"
    assert state["requires_user_action"] is False
    assert state["review_type"] == ""
    assert state["review_items"] == []


def test_approve_uses_edited_selected_papers():
    state = human_review_node(
        {
            "review_type": "selected_papers",
            "human_action": "approve",
            "selected_papers": [
                {
                    "paper_id": "paper_old",
                    "title": "Old Paper",
                    "evidence_level": "abstract_only",
                }
            ],
            "edited_review_items": [
                {
                    "paper_id": "paper_new",
                    "title": "New Selected Paper",
                    "evidence_level": "full_text",
                }
            ],
        }
    )

    assert state["review_status"] == "approved"
    assert state["next_node"] == "reading_agent"
    assert [paper["paper_id"] for paper in state["selected_papers"]] == ["paper_new"]
    assert state["evidence_levels"]["paper_new"] == "full_text"


def test_expand_search_routes_to_query_planner():
    state = human_review_node(
        {
            "review_type": "selected_papers",
            "human_action": "expand_search",
            "human_feedback": "补充 2024 年之后的 RAG 评测论文",
            "search_queries": ["old query"],
            "paper_candidates": [{"paper_id": "paper_001"}],
        }
    )

    assert state["review_status"] == "expand_search"
    assert state["next_node"] == "query_planner_agent"
    assert "补充 2024 年之后的 RAG 评测论文" in state["memory_context"]
    assert state["search_queries"] == []
    assert state["paper_candidates"] == []
    assert state["review_type"] == ""
    assert state["review_items"] == []


def test_upload_pdf_routes_to_pdf_parse_node():
    state = human_review_node(
        {"review_type": "selected_papers", "human_action": "upload_pdf"}
    )

    assert state["review_status"] == "upload_pdf"
    assert state["next_node"] == "pdf_parse_tool"
    assert state["review_type"] == ""
    assert state["review_items"] == []


def test_upload_pdf_parses_pdf_and_updates_paper_state(tmp_path):
    import fitz

    pdf_path = tmp_path / "paper.pdf"
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Uploaded PDF content for RAG evaluation.")
    document.save(pdf_path)
    document.close()

    state = continue_workflow_from_state(
        {
            "review_type": "selected_papers",
            "selected_papers": [
                {
                    "paper_id": "paper_001",
                    "title": "RAG Evaluation",
                    "evidence_level": "abstract_only",
                }
            ],
            "evidence_levels": {"paper_001": "abstract_only"},
        },
        start_node="human_review",
        state_updates={
            "human_action": "upload_pdf",
            "uploaded_pdfs": [{"paper_id": "paper_001", "path": str(pdf_path)}],
        },
        max_steps=2,
    )

    assert state["next_node"] == "reading_agent"
    assert "Uploaded PDF content" in state["parsed_papers"]["paper_001"]
    assert state["evidence_levels"]["paper_001"] == "full_text"
    assert state["selected_papers"][0]["local_pdf_path"] == str(pdf_path)


def test_upload_pdf_uses_edited_selected_papers_before_parsing(tmp_path):
    import fitz

    pdf_path = tmp_path / "candidate.pdf"
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Candidate PDF content for selected paper.")
    document.save(pdf_path)
    document.close()

    state = continue_workflow_from_state(
        {
            "review_type": "selected_papers",
            "selected_papers": [
                {
                    "paper_id": "paper_old",
                    "title": "Old Paper",
                    "evidence_level": "abstract_only",
                }
            ],
            "evidence_levels": {"paper_old": "abstract_only"},
        },
        start_node="human_review",
        state_updates={
            "human_action": "upload_pdf",
            "edited_review_items": [
                {
                    "paper_id": "paper_new",
                    "title": "New Selected Paper",
                    "evidence_level": "abstract_only",
                }
            ],
            "uploaded_pdfs": [{"paper_id": "paper_new", "path": str(pdf_path)}],
        },
        max_steps=2,
    )

    assert state["next_node"] == "reading_agent"
    assert [paper["paper_id"] for paper in state["selected_papers"]] == ["paper_new"]
    assert "Candidate PDF content" in state["parsed_papers"]["paper_new"]
    assert state["evidence_levels"]["paper_new"] == "full_text"
    assert state["selected_papers"][0]["local_pdf_path"] == str(pdf_path)


def test_upload_pdf_imports_local_pdf_without_arxiv_metadata(tmp_path):
    import fitz

    pdf_path = tmp_path / "my_uploaded_survey.pdf"
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Local uploaded PDF content.")
    document.save(pdf_path)
    document.close()

    state = continue_workflow_from_state(
        {
            "review_type": "selected_papers",
            "selected_papers": [
                {
                    "paper_id": "arxiv:2401.00001",
                    "title": "Wrong Arxiv Title",
                    "source": "arxiv",
                    "evidence_level": "abstract_only",
                }
            ],
            "evidence_levels": {"arxiv:2401.00001": "abstract_only"},
        },
        start_node="human_review",
        state_updates={
            "human_action": "upload_pdf",
            "edited_review_items": [
                {
                    "paper_id": "arxiv:2401.00001",
                    "title": "Wrong Arxiv Title",
                    "source": "arxiv",
                    "evidence_level": "abstract_only",
                },
                {
                    "paper_id": "local_pdf:my_uploaded_survey",
                    "title": "my_uploaded_survey",
                    "source": "local_pdf",
                    "evidence_level": "full_text",
                    "local_pdf_path": str(pdf_path),
                    "fulltext_available": True,
                }
            ],
            "uploaded_pdfs": [
                {
                    "paper_id": "local_pdf:my_uploaded_survey",
                    "path": str(pdf_path),
                    "title": "my_uploaded_survey",
                    "source": "local_pdf",
                }
            ],
        },
        max_steps=2,
    )

    local_papers = [
        paper for paper in state["selected_papers"] if paper["source"] == "local_pdf"
    ]
    selected_ids = {paper["paper_id"] for paper in state["selected_papers"]}
    assert selected_ids == {"arxiv:2401.00001", "local_pdf:my_uploaded_survey"}
    assert len(local_papers) == 1
    assert local_papers[0]["title"] == "my_uploaded_survey"
    assert local_papers[0]["paper_id"] == "local_pdf:my_uploaded_survey"
    assert local_papers[0]["arxiv_id"] is None
    assert local_papers[0]["local_pdf_path"] == str(pdf_path)
    assert "Local uploaded PDF content" in state["parsed_papers"]["local_pdf:my_uploaded_survey"]


def test_reject_routes_to_supervisor():
    state = human_review_node(
        {"review_type": "selected_papers", "human_action": "reject"}
    )

    assert state["review_status"] == "rejected"
    assert state["next_node"] == "supervisor_agent"


def test_reject_literature_matrix_removes_rejected_paper_and_continues_to_writer():
    state = human_review_node(
        {
            "review_type": "literature_matrix",
            "human_action": "reject",
            "literature_matrix": [
                {"paper_id": "paper_keep", "title": "Keep"},
                {"paper_id": "paper_drop", "title": "Drop"},
            ],
            "selected_papers": [
                {"paper_id": "paper_keep", "title": "Keep"},
                {"paper_id": "paper_drop", "title": "Drop"},
            ],
            "reading_notes": [
                {"paper_id": "paper_keep"},
                {"paper_id": "paper_drop"},
            ],
            "paper_notes": {
                "paper_keep": {"paper_id": "paper_keep"},
                "paper_drop": {"paper_id": "paper_drop"},
            },
            "evidence_levels": {
                "paper_keep": "abstract_only",
                "paper_drop": "full_text",
            },
            "parsed_papers": {
                "paper_drop": "Dropped text.",
            },
            "edited_review_items": [
                {"paper_id": "paper_drop", "title": "Drop"},
            ],
        }
    )

    assert state["review_status"] == "rejected"
    assert state["next_node"] == "evidence_synthesis"
    assert [row["paper_id"] for row in state["literature_matrix"]] == ["paper_keep"]
    assert [paper["paper_id"] for paper in state["selected_papers"]] == ["paper_keep"]
    assert state["reading_notes"] == [{"paper_id": "paper_keep"}]
    assert "paper_drop" not in state["paper_notes"]
    assert "paper_drop" not in state["evidence_levels"]
    assert "paper_drop" not in state["parsed_papers"]


def test_reject_last_literature_matrix_row_stops_without_replanning():
    state = human_review_node(
        {
            "review_type": "literature_matrix",
            "human_action": "reject",
            "literature_matrix": [
                {"paper_id": "paper_drop", "title": "Drop"},
            ],
            "selected_papers": [
                {"paper_id": "paper_drop", "title": "Drop"},
            ],
            "edited_review_items": [
                {"paper_id": "paper_drop", "title": "Drop"},
            ],
        }
    )

    assert state["review_status"] == "rejected"
    assert state["next_node"] == "end"
    assert state["literature_matrix"] == []
    assert "没有可用于生成综述正文的文献" in state["final_report"]


def test_reject_fulltext_required_removes_papers_and_returns_to_reading():
    state = human_review_node(
        {
            "review_type": "fulltext_required",
            "human_action": "reject",
            "selected_papers": [
                {"paper_id": "paper_keep", "title": "Keep"},
                {"paper_id": "paper_drop", "title": "Drop"},
            ],
            "evidence_levels": {
                "paper_keep": "abstract_only",
                "paper_drop": "full_text",
            },
            "review_items": [
                {"paper_id": "paper_drop", "title": "Drop"},
            ],
        }
    )

    assert state["review_status"] == "fulltext_rejected"
    assert state["next_node"] == "reading_agent"
    assert [paper["paper_id"] for paper in state["selected_papers"]] == ["paper_keep"]
    assert "paper_drop" not in state["evidence_levels"]
    assert state["abandoned_paper_ids"] == ["paper_drop"]


def test_edit_selected_papers_updates_selected_papers_and_continues_to_reading():
    state = human_review_node(
        {
            "review_type": "selected_papers",
            "human_action": "edit",
            "edited_review_items": [
                {
                    "paper_id": "paper_001",
                    "title": "Edited Paper",
                    "evidence_level": "full_text",
                }
            ],
        }
    )

    assert state["review_status"] == "edited"
    assert state["next_node"] == "reading_agent"
    assert state["selected_papers"][0]["title"] == "Edited Paper"
    assert state["evidence_levels"]["paper_001"] == "full_text"


def test_edit_literature_matrix_updates_matrix_and_continues_to_writer():
    state = human_review_node(
        {
            "review_type": "literature_matrix",
            "human_action": "edit",
            "edited_review_items": [
                {"paper_id": "paper_001", "method": "Edited Method"}
            ],
        }
    )

    assert state["review_status"] == "edited"
    assert state["next_node"] == "evidence_synthesis"
    assert state["literature_matrix"][0]["method"] == "Edited Method"


def test_config_required_pauses_and_config_done_resumes():
    paused = human_config_review_node(
        {
            "resume_node": "query_planner_agent",
            "missing_api_keys": ["LLM_API_KEY"],
        }
    )
    resumed = human_config_review_node(
        {
            "resume_node": "query_planner_agent",
            "human_action": "config_done",
        }
    )

    assert paused["requires_user_action"] is True
    assert paused["next_node"] == "end"
    assert resumed["review_status"] == "config_done"
    assert resumed["next_node"] == "query_planner_agent"
