import asyncio
from threading import Barrier

import httpx

from app.tools import async_search
from app.tools.async_search import search_all_sources_async
from app.tools.schemas import ToolResult


def _paper(paper_id: str, source: str, doi: str | None = None) -> dict:
    return {
        "paper_id": paper_id,
        "title": paper_id,
        "authors": [],
        "year": 2025,
        "abstract": "Abstract",
        "doi": doi,
        "source": source,
        "url": f"https://example.org/{paper_id}",
        "pdf_url": None,
        "pdf_urls": [],
        "citation_count": 0,
        "fulltext_available": False,
        "evidence_level": "abstract_only",
    }


def test_openalex_metadata_lookups_run_in_parallel_without_adding_candidates():
    barrier = Barrier(2)

    def fake_arxiv(queries, max_results):
        return ToolResult(
            tool_name="arxiv_search_tool",
            status="success",
            result=[
                _paper("arxiv-1", "arxiv"),
                _paper("arxiv-2", "arxiv"),
            ],
        )

    def fake_openalex(query, max_results):
        barrier.wait(timeout=2)
        metadata = _paper(f"openalex-{query}", "openalex", f"10.1/{query}")
        metadata["title"] = query
        metadata["citation_count"] = 7
        metadata["pdf_url"] = "https://openalex.example/paper.pdf"
        metadata["pdf_urls"] = [metadata["pdf_url"]]
        return ToolResult(
            tool_name="openalex_search_tool",
            status="success",
            result=[metadata],
        )

    def fake_unpaywall(doi):
        return ToolResult(
            tool_name="unpaywall_access_tool",
            status="success",
            result={
                "doi": doi,
                "is_oa": True,
                "pdf_url": "https://example.org/paper.pdf",
                "pdf_urls": ["https://example.org/paper.pdf"],
                "landing_page_url": "https://example.org/paper",
            },
        )

    result = asyncio.run(
        search_all_sources_async(
            "RAG evaluation",
            sources=["arxiv", "openalex"],
            arxiv_search=fake_arxiv,
            openalex_search=fake_openalex,
            unpaywall_lookup=fake_unpaywall,
        )
    )

    assert [paper["paper_id"] for paper in result["results"]] == [
        "arxiv-1",
        "arxiv-2",
    ]
    assert {paper["source"] for paper in result["results"]} == {"arxiv"}
    assert all(paper["metadata_sources"] == ["openalex"] for paper in result["results"])
    assert all(paper["citation_count"] == 7 for paper in result["results"])
    assert all(
        "https://openalex.example/paper.pdf" not in paper["pdf_urls"]
        for paper in result["results"]
    )


def test_arxiv_failure_does_not_fall_back_to_openalex_candidates():
    openalex_calls = []

    def failed_arxiv(queries, max_results):
        raise TimeoutError("arxiv timeout")

    def successful_openalex(query, max_results):
        openalex_calls.append(query)
        return ToolResult(
            tool_name="openalex_search_tool",
            status="success",
            result=[_paper("openalex-1", "openalex")],
        )

    result = asyncio.run(
        search_all_sources_async(
            "RAG evaluation",
            sources=["arxiv", "openalex"],
            arxiv_search=failed_arxiv,
            openalex_search=successful_openalex,
            unpaywall_lookup=lambda doi: None,
        )
    )

    assert result["results"] == []
    assert openalex_calls == []
    assert result["errors"][0]["source"] == "arxiv"
    assert result["errors"][0]["error_type"] == "execution_error"


def test_same_query_and_doi_use_sqlite_cache_on_second_call(monkeypatch):
    memory_cache = {}
    search_calls = []
    unpaywall_calls = []
    monkeypatch.setattr(async_search, "get_cache", memory_cache.get)
    monkeypatch.setattr(
        async_search,
        "set_cache",
        lambda key, cache_type, value: memory_cache.__setitem__(key, value),
    )

    def fake_arxiv(queries, max_results):
        search_calls.append((queries, max_results))
        return ToolResult(
            tool_name="arxiv_search_tool",
            status="success",
            result=[_paper("arxiv-cache", "arxiv")],
        )

    def fake_unpaywall(doi):
        unpaywall_calls.append(doi)
        return ToolResult(
            tool_name="unpaywall_access_tool",
            status="success",
            result={"doi": doi, "is_oa": False, "pdf_urls": []},
        )

    async def exercise_cache():
        first_search = await async_search._cached_tool_call(
            "arxiv",
            "cache query",
            5,
            fake_arxiv,
            ["cache query"],
            5,
            use_cache=True,
        )
        second_search = await async_search._cached_tool_call(
            "arxiv",
            "cache query",
            5,
            fake_arxiv,
            ["cache query"],
            5,
            use_cache=True,
        )
        first_doi = await async_search._cached_unpaywall(
            "10.1000/cache",
            fake_unpaywall,
            True,
        )
        second_doi = await async_search._cached_unpaywall(
            "10.1000/cache",
            fake_unpaywall,
            True,
        )
        return first_search, second_search, first_doi, second_doi

    _, second_search, _, second_doi = asyncio.run(exercise_cache())

    assert len(search_calls) == 1
    assert len(unpaywall_calls) == 1
    assert second_search.metadata["sqlite_cache_hit"] is True
    assert second_doi.metadata["sqlite_cache_hit"] is True


def test_async_tools_do_not_use_worker_threads(monkeypatch):
    async def fake_arxiv(queries, max_results, client=None):
        assert isinstance(client, httpx.AsyncClient)
        return ToolResult(
            tool_name="arxiv_search_tool",
            status="success",
            result=[_paper("arxiv-native", "arxiv")],
        )

    async def fake_openalex(query, max_results, client=None):
        assert isinstance(client, httpx.AsyncClient)
        return ToolResult(
            tool_name="openalex_search_tool",
            status="success",
            result=[_paper("openalex-native", "openalex")],
        )

    async def fake_unpaywall(doi, client=None):
        raise AssertionError("没有 DOI 时不应调用 Unpaywall")

    async def fail_to_thread(*args, **kwargs):
        raise AssertionError("原生异步工具不应进入 asyncio.to_thread")

    monkeypatch.setattr(async_search.asyncio, "to_thread", fail_to_thread)

    async def exercise():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(500, request=request)
            )
        ) as client:
            return await search_all_sources_async(
                "native async",
                arxiv_search=fake_arxiv,
                openalex_search=fake_openalex,
                unpaywall_lookup=fake_unpaywall,
                client=client,
            )

    result = asyncio.run(exercise())

    assert {paper["paper_id"] for paper in result["results"]} == {
        "arxiv-native",
    }
