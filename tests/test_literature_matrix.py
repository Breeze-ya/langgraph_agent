from app.literature.matrix import ABSTRACT_ONLY_ROLE, build_literature_matrix


def test_paper_notes_convert_to_literature_matrix():
    state = build_literature_matrix(
        {
            "selected_papers": [
                {
                    "paper_id": "paper_001",
                    "title": "RAG Evaluation",
                    "year": 2024,
                    "source": "arxiv",
                }
            ],
            "evidence_levels": {"paper_001": "full_text"},
            "paper_notes": {
                "paper_001": {
                    "paper_id": "paper_001",
                    "title": "RAG Evaluation",
                    "research_problem": "Evaluate RAG.",
                    "method": "Benchmarking.",
                    "dataset": "RAGBench",
                    "metrics": "faithfulness",
                    "main_findings": "Evaluation is multi-step.",
                    "limitations": "Small benchmark.",
                }
            },
        }
    )

    row = state["literature_matrix"][0]
    assert row["paper_id"] == "paper_001"
    assert row["evidence_level"] == "full_text"
    assert row["method"] == "Benchmarking."


def test_literature_matrix_fills_missing_fields():
    state = build_literature_matrix(
        {
            "selected_papers": [{"paper_id": "paper_001", "title": "A"}],
            "evidence_levels": {"paper_001": "full_text"},
            "paper_notes": {"paper_001": {"paper_id": "paper_001"}},
        }
    )

    row = state["literature_matrix"][0]
    assert row["dataset"] == "未提供"
    assert row["metrics"] == "未提供"


def test_abstract_only_role_is_not_deep_reading():
    state = build_literature_matrix(
        {
            "selected_papers": [{"paper_id": "paper_abs", "title": "A"}],
            "evidence_levels": {"paper_abs": "abstract_only"},
            "paper_notes": {"paper_abs": {"paper_id": "paper_abs"}},
        }
    )

    assert state["literature_matrix"][0]["role_in_survey"] == ABSTRACT_ONLY_ROLE
    assert "重点精读论文" not in state["literature_matrix"][0]["role_in_survey"]


def test_metadata_only_does_not_enter_main_matrix():
    state = build_literature_matrix(
        {
            "selected_papers": [{"paper_id": "paper_meta", "title": "M"}],
            "evidence_levels": {"paper_meta": "metadata_only"},
            "paper_notes": {"paper_meta": {"paper_id": "paper_meta"}},
        }
    )

    assert state["literature_matrix"] == []
    assert state["metadata_only_papers"]
