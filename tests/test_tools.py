from pathlib import Path

from app.config.env import load_env_file
from app.tools import arxiv_search_tool
from app.tools.arxiv_search_tool import search_arxiv
from app.tools.citation_format_tool import format_citation
from app.tools.config_check_tool import check_required_env
from app.tools.openalex_search_tool import _abstract_from_inverted_index, search_openalex
from app.tools.paper_dedup_tool import dedup_papers
from app.tools.paper_rank_tool import rank_papers
from app.tools.report_write_tool import write_markdown_report
from app.tools.schemas import Paper


def make_paper(**overrides) -> Paper:
    data = {
        "paper_id": "paper_001",
        "title": "Retrieval Augmented Generation Evaluation",
        "authors": ["Alice Zhang", "Bob Wang"],
        "year": 2024,
        "abstract": "A study about RAG evaluation metrics and benchmarks.",
        "doi": "10.1000/rag.001",
        "arxiv_id": None,
        "source": "test",
        "url": "https://example.org/paper",
        "pdf_url": None,
        "citation_count": 5,
        "fulltext_available": False,
    }
    data.update(overrides)
    return Paper(**data)


def test_dedup_papers_by_same_doi_keeps_more_complete_record():
    sparse = make_paper(
        paper_id="paper_sparse",
        title="RAG Evaluation",
        authors=[],
        abstract=None,
        doi="10.1000/RAG.001",
        url=None,
    )
    complete = make_paper(
        paper_id="paper_complete",
        title="RAG Evaluation Extended",
        doi="10.1000/rag.001",
        pdf_url="https://example.org/paper.pdf",
    )

    result = dedup_papers([sparse, complete])

    assert len(result) == 1
    assert result[0].paper_id == "paper_complete"
    assert result[0].pdf_url == "https://example.org/paper.pdf"


def test_dedup_papers_by_same_arxiv_id():
    first = make_paper(paper_id="a", doi=None, arxiv_id="2401.00001")
    second = make_paper(
        paper_id="b",
        title="Different Title",
        doi=None,
        arxiv_id="2401.00001",
        citation_count=20,
    )

    result = dedup_papers([first, second])

    assert len(result) == 1


def test_dedup_papers_by_normalized_title():
    first = make_paper(paper_id="a", doi=None, arxiv_id=None)
    second = make_paper(
        paper_id="b",
        title="Retrieval augmented generation: evaluation!",
        doi=None,
        arxiv_id=None,
    )

    result = dedup_papers([first, second])

    assert len(result) == 1


def test_rank_papers_writes_relevance_score_and_orders_results():
    weak = make_paper(
        paper_id="weak",
        title="Unrelated Systems",
        abstract="A general systems paper.",
        year=2018,
        citation_count=0,
    )
    strong = make_paper(
        paper_id="strong",
        title="RAG Evaluation Metrics Benchmark",
        abstract="Retrieval augmented generation evaluation metrics.",
        year=2025,
        citation_count=50,
        pdf_url="https://example.org/strong.pdf",
    )

    result = rank_papers([weak, strong], query="RAG evaluation metrics")

    assert result[0].paper_id == "strong"
    assert result[0].relevance_score > result[1].relevance_score
    assert result[0].relevance_score > 0


def test_citation_format_tool_outputs_non_empty_strings():
    paper = make_paper()

    assert format_citation(paper, style="gbt7714")
    assert format_citation(paper, style="apa")
    assert format_citation(paper, style="ieee")


def test_report_write_tool_saves_markdown(tmp_path: Path):
    output_path = tmp_path / "reports" / "survey.md"

    saved_path = write_markdown_report("# 测试报告", str(output_path))

    assert Path(saved_path).exists()
    assert output_path.read_text(encoding="utf-8") == "# 测试报告"


def test_config_check_returns_config_required_for_missing_env(monkeypatch):
    monkeypatch.setenv("APP_DISABLE_DOTENV", "1")
    monkeypatch.delenv("UNPAYWALL_EMAIL", raising=False)

    result = check_required_env(["UNPAYWALL_EMAIL"], "unpaywall_tool")

    assert result.status == "failed"
    assert result.metadata["error_type"] == "config_required"
    assert result.metadata["missing_env_vars"] == ["UNPAYWALL_EMAIL"]


def test_openalex_requires_api_key(monkeypatch):
    monkeypatch.setenv("APP_DISABLE_DOTENV", "1")
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    monkeypatch.delenv("OPENALEX_MAILTO", raising=False)

    result = search_openalex("retrieval augmented generation", max_results=1)

    assert result.status == "failed"
    assert result.metadata["error_type"] == "config_required"
    assert result.metadata["missing_env_vars"] == ["OPENALEX_API_KEY"]


def test_openalex_abstract_inverted_index_is_reconstructed():
    abstract = _abstract_from_inverted_index(
        {
            "Retrieval": [0],
            "augmented": [1],
            "generation": [2],
        }
    )

    assert abstract == "Retrieval augmented generation"


def test_arxiv_timeout_returns_failed_tool_result(monkeypatch):
    def raise_timeout(*args, **kwargs):
        raise TimeoutError("read operation timed out")

    monkeypatch.setattr(arxiv_search_tool, "urlopen", raise_timeout)
    monkeypatch.setattr(arxiv_search_tool, "sleep", lambda seconds: None)

    result = search_arxiv("RAG evaluation", max_results=3, retries=2)

    assert result.status == "failed"
    assert result.metadata["error_type"] == "network_error"
    assert result.metadata["attempts"] == 2


def test_env_file_loader_sets_missing_environment_variables(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_API_KEY=file-key\nLLM_MODEL=deepseek-chat\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("APP_DISABLE_DOTENV", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    loaded_path = load_env_file(env_file)

    assert loaded_path == env_file
    assert check_required_env(["LLM_API_KEY"], "query_planner_agent").status == "success"
