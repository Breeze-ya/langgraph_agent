from app.literature.evidence import apply_evidence_grading, decide_evidence_level
from app.tools.evidence_grading_tool import grade_evidence
from app.tools.schemas import Paper


def make_paper(**overrides) -> Paper:
    data = {
        "paper_id": "paper_001",
        "title": "Retrieval Augmented Generation Evaluation",
        "authors": [],
        "year": None,
        "abstract": None,
        "doi": "10.1000/rag.001",
        "arxiv_id": None,
        "source": "test",
        "url": None,
        "pdf_url": None,
        "citation_count": 0,
        "fulltext_available": False,
    }
    data.update(overrides)
    return Paper(**data)


def test_paper_with_pdf_url_is_not_full_text_before_download_verification():
    paper = make_paper(pdf_url="https://example.org/paper.pdf")

    result = grade_evidence(paper)

    assert result.evidence_level == "metadata_only"
    assert result.fulltext_available is False


def test_paper_with_local_pdf_path_is_full_text():
    paper = {"paper_id": "paper_local", "title": "Local PDF", "local_pdf_path": "data/a.pdf"}

    assert decide_evidence_level(paper) == "full_text"


def test_paper_with_fulltext_flag_is_full_text():
    paper = make_paper(fulltext_available=True)

    result = grade_evidence(paper)

    assert result.evidence_level == "full_text"


def test_paper_with_only_abstract_is_abstract_only():
    paper = make_paper(abstract="This paper has an abstract.")

    result = grade_evidence(paper)

    assert result.evidence_level == "abstract_only"


def test_paper_with_only_title_and_doi_is_metadata_only():
    paper = make_paper()

    result = grade_evidence(paper)

    assert result.evidence_level == "metadata_only"


def test_metadata_only_paper_is_separated_before_reading_agent():
    state = apply_evidence_grading(
        {
            "selected_papers": [
                {
                    "paper_id": "paper_pdf",
                    "title": "PDF Paper",
                    "pdf_url": "https://example.org/a.pdf",
                    "abstract": "Abstract before PDF verification.",
                },
                {
                    "paper_id": "paper_abs",
                    "title": "Abstract Paper",
                    "abstract": "This paper has an abstract.",
                },
                {"paper_id": "paper_meta", "title": "Metadata Paper"},
            ]
        }
    )

    assert state["evidence_levels"]["paper_pdf"] == "abstract_only"
    assert state["evidence_levels"]["paper_abs"] == "abstract_only"
    assert state["evidence_levels"]["paper_meta"] == "metadata_only"
    assert [paper["paper_id"] for paper in state["metadata_only_papers"]] == [
        "paper_meta"
    ]
