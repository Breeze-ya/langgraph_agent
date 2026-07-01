import asyncio

import httpx

from app.tools.arxiv_search_tool import search_arxiv_queries_async
from app.tools.openalex_search_tool import search_openalex_async
from app.tools.unpaywall_tool import check_unpaywall_access_async


def _run_with_mock_client(handler, coroutine_factory):
    async def exercise():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await coroutine_factory(client)

    return asyncio.run(exercise())


def test_arxiv_search_uses_native_async_http():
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

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["max_results"] == "5"
        return httpx.Response(200, content=response_xml)

    result = _run_with_mock_client(
        handler,
        lambda client: search_arxiv_queries_async(
            ["RAG evaluation"],
            max_results=5,
            use_cache=False,
            client=client,
        ),
    )

    assert result.status == "success"
    assert result.result[0]["paper_id"] == "arxiv:2401.00001v1"
    assert result.metadata["transport"] == "httpx_async"


def test_openalex_search_uses_native_async_http(monkeypatch):
    monkeypatch.setenv("APP_DISABLE_DOTENV", "1")
    monkeypatch.setenv("OPENALEX_API_KEY", "test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["api_key"] == "test-key"
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "https://openalex.org/W1",
                        "display_name": "Native async retrieval",
                        "publication_year": 2025,
                        "authorships": [],
                        "cited_by_count": 3,
                    }
                ]
            },
        )

    result = _run_with_mock_client(
        handler,
        lambda client: search_openalex_async("async retrieval", client=client),
    )

    assert result.status == "success"
    assert result.result[0]["title"] == "Native async retrieval"
    assert result.metadata["transport"] == "httpx_async"


def test_unpaywall_access_check_uses_native_async_http(monkeypatch):
    monkeypatch.setenv("APP_DISABLE_DOTENV", "1")
    monkeypatch.setenv("UNPAYWALL_EMAIL", "test@example.com")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["email"] == "test@example.com"
        return httpx.Response(
            200,
            json={
                "is_oa": True,
                "best_oa_location": {
                    "url_for_pdf": "https://example.org/paper.pdf",
                    "url_for_landing_page": "https://example.org/paper",
                },
                "oa_locations": [],
            },
        )

    result = _run_with_mock_client(
        handler,
        lambda client: check_unpaywall_access_async(
            "10.1000/native-async",
            client=client,
        ),
    )

    assert result.status == "success"
    assert result.tool_name == "unpaywall_access_tool"
    assert result.result["is_oa"] is True
    assert "pdf_url" not in result.result
    assert result.metadata["role"] == "access_check"
    assert result.metadata["transport"] == "httpx_async"
