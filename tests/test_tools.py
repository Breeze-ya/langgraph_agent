from pathlib import Path
from urllib.parse import parse_qs, urlparse

from app.config.env import load_env_file
from app.tools import arxiv_search_tool
from app.tools import arxiv_cache
from app.tools.arxiv_search_tool import search_arxiv, search_arxiv_queries
from app.tools.citation_format_tool import format_citation
from app.tools.config_check_tool import check_required_env
from app.tools.oa_pdf_candidates import unpaywall_pdf_candidates
from app.tools.openalex_search_tool import (
    _abstract_from_inverted_index,
    _work_to_paper,
    search_openalex,
)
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


def test_dedup_prefers_zotero_record_for_local_fulltext_access():
    arxiv = make_paper(
        paper_id="arxiv:1234.5678",
        title="Shared Paper",
        arxiv_id="1234.5678",
        source="arxiv",
        pdf_url="https://arxiv.org/pdf/1234.5678",
    )
    zotero = make_paper(
        paper_id="zotero:ABC12345",
        title="Shared Paper",
        arxiv_id="1234.5678",
        source="zotero",
        zotero_item_key="ABC12345",
        local_library=True,
    )

    result = dedup_papers([arxiv, zotero])

    assert len(result) == 1
    assert result[0].source == "zotero"
    assert result[0].zotero_item_key == "ABC12345"
    assert result[0].pdf_url == "https://arxiv.org/pdf/1234.5678"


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


def test_openalex_uses_location_pdf_without_claiming_verified_fulltext():
    paper = _work_to_paper(
        {
            "id": "https://openalex.org/W1",
            "display_name": "OA Paper",
            "abstract_inverted_index": {"Open": [0], "access": [1]},
            "open_access": {"oa_url": "https://publisher.example.org/article"},
            "best_oa_location": {
                "pdf_url": "https://repository.example.org/paper.pdf"
            },
        }
    )

    assert paper.pdf_url == "https://repository.example.org/paper.pdf"
    assert paper.pdf_urls == ["https://repository.example.org/paper.pdf"]
    assert paper.fulltext_available is False
    assert paper.evidence_level == "abstract_only"


def test_unpaywall_keeps_multiple_direct_pdf_candidates():
    candidates = unpaywall_pdf_candidates(
        {
            "best_oa_location": {"url_for_pdf": "https://publisher.example/a.pdf"},
            "oa_locations": [
                {"url_for_pdf": "https://publisher.example/a.pdf"},
                {"url_for_pdf": "https://repository.example/a.pdf"},
                {"url_for_pdf": None},
            ],
        }
    )

    assert candidates == [
        "https://publisher.example/a.pdf",
        "https://repository.example/a.pdf",
    ]


def test_arxiv_timeout_returns_failed_tool_result(monkeypatch):
    def raise_timeout(*args, **kwargs):
        raise TimeoutError("read operation timed out")

    monkeypatch.setattr(arxiv_search_tool, "urlopen", raise_timeout)
    monkeypatch.setattr(arxiv_search_tool, "sleep", lambda seconds: None)

    result = search_arxiv(
        "RAG evaluation",
        max_results=3,
        retries=2,
        use_cache=False,
    )

    assert result.status == "failed"
    assert result.metadata["error_type"] == "network_error"
    assert result.metadata["attempts"] == 2


def test_arxiv_queries_are_batched_and_cached(tmp_path, monkeypatch):
    response_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2401.00001v1</id>
        <title>RAG Evaluation</title>
        <summary>Evaluation summary.</summary>
        <published>2024-01-01T00:00:00Z</published>
        <author><name>Alice</name></author>
        <link title="pdf" href="https://arxiv.org/pdf/2401.00001v1" />
      </entry>
    </feed>"""
    requested_urls = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return response_xml

    def fake_urlopen(request, timeout):
        requested_urls.append(request.full_url)
        return FakeResponse()

    monkeypatch.setattr(arxiv_cache, "ARXIV_CACHE_DIR", tmp_path)
    monkeypatch.setattr(arxiv_search_tool, "urlopen", fake_urlopen)

    queries = ['"retrieval augmented generation" evaluation', "RAG benchmark"]
    first = search_arxiv_queries(queries, max_results=20)
    second = search_arxiv_queries(queries, max_results=20)

    assert first.status == "success"
    assert first.metadata["batched"] is True
    assert first.metadata["cache_hit"] is False
    assert second.metadata["cache_hit"] is True
    assert len(requested_urls) == 1
    search_query = parse_qs(urlparse(requested_urls[0]).query)["search_query"][0]
    assert 'all:"retrieval augmented generation"' in search_query
    assert " OR " in search_query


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
