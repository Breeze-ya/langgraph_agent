import json
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import httpx

from app.tools.config_check_tool import check_required_env
from app.tools.oa_pdf_candidates import openalex_pdf_candidates
from app.tools.schemas import Paper, ToolResult


OPENALEX_API_URL = "https://api.openalex.org/works"


def _work_to_paper(work: dict) -> Paper:
    authorships = work.get("authorships") or []
    authors = [
        item.get("author", {}).get("display_name", "")
        for item in authorships
        if item.get("author", {}).get("display_name")
    ]
    doi = work.get("doi")
    if doi and doi.startswith("https://doi.org/"):
        doi = doi.removeprefix("https://doi.org/")
    pdf_urls = openalex_pdf_candidates(work)
    pdf_url = pdf_urls[0] if pdf_urls else None
    abstract = _abstract_from_inverted_index(work.get("abstract_inverted_index"))

    return Paper(
        paper_id=work.get("id", work.get("display_name", "openalex:unknown")),
        title=work.get("display_name") or "Untitled",
        authors=authors,
        year=work.get("publication_year"),
        abstract=abstract,
        doi=doi,
        source="openalex",
        url=work.get("id"),
        pdf_url=pdf_url,
        pdf_urls=pdf_urls,
        citation_count=work.get("cited_by_count") or 0,
        fulltext_available=False,
        evidence_level="abstract_only" if abstract else "metadata_only",
    )


def _abstract_from_inverted_index(index: dict | None) -> str | None:
    if not index:
        return None
    positioned_words = []
    for word, positions in index.items():
        for position in positions:
            positioned_words.append((position, word))
    if not positioned_words:
        return None
    return " ".join(word for _, word in sorted(positioned_words))


def search_openalex(query: str, max_results: int = 10) -> ToolResult:
    config = check_required_env(["OPENALEX_API_KEY"], "openalex_search_tool")
    if config.status == "failed":
        return config

    from os import getenv

    params = urlencode(
        {
            "search": query,
            "per-page": max_results,
            "api_key": getenv("OPENALEX_API_KEY"),
        }
    )
    url = f"{OPENALEX_API_URL}?{params}"
    request = Request(
        url,
        headers={"User-Agent": "langgraph-paper-survey-agent/0.1"},
        method="GET",
    )

    try:
        with urlopen(request, timeout=20) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (URLError, json.JSONDecodeError) as exc:
        return ToolResult(
            tool_name="openalex_search_tool",
            status="failed",
            result=[],
            error=f"OpenAlex 请求失败：{exc}",
            metadata={"error_type": "network_error", "query": query},
        )

    papers = [_work_to_paper(item) for item in data.get("results", [])]
    return ToolResult(
        tool_name="openalex_search_tool",
        status="success",
        result=[paper.model_dump() for paper in papers],
        metadata={"query": query, "max_results": max_results},
    )


async def search_openalex_async(
    query: str,
    max_results: int = 10,
    client: httpx.AsyncClient | None = None,
) -> ToolResult:
    config = check_required_env(["OPENALEX_API_KEY"], "openalex_search_tool")
    if config.status == "failed":
        return config

    from os import getenv

    owns_client = client is None
    active_client = client or httpx.AsyncClient(
        timeout=httpx.Timeout(20),
        follow_redirects=True,
        headers={"User-Agent": "langgraph-paper-survey-agent/0.1"},
    )
    try:
        response = await active_client.get(
            OPENALEX_API_URL,
            params={
                "search": query,
                "per-page": max_results,
                "api_key": getenv("OPENALEX_API_KEY"),
            },
        )
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        return ToolResult(
            tool_name="openalex_search_tool",
            status="failed",
            result=[],
            error=f"OpenAlex 异步请求失败：{exc}",
            metadata={
                "error_type": "network_error",
                "query": query,
                "transport": "httpx_async",
            },
        )
    finally:
        if owns_client:
            await active_client.aclose()

    papers = [_work_to_paper(item) for item in data.get("results", [])]
    return ToolResult(
        tool_name="openalex_search_tool",
        status="success",
        result=[paper.model_dump() for paper in papers],
        metadata={
            "query": query,
            "max_results": max_results,
            "transport": "httpx_async",
        },
    )


def lookup_openalex_metadata(title: str, max_results: int = 5) -> ToolResult:
    result = search_openalex(title, max_results=max_results)
    return result.model_copy(
        update={
            "tool_name": "openalex_metadata_tool",
            "metadata": {**result.metadata, "role": "metadata_enrichment"},
        }
    )


async def lookup_openalex_metadata_async(
    title: str,
    max_results: int = 5,
    client: httpx.AsyncClient | None = None,
) -> ToolResult:
    result = await search_openalex_async(
        title,
        max_results=max_results,
        client=client,
    )
    return result.model_copy(
        update={
            "tool_name": "openalex_metadata_tool",
            "metadata": {**result.metadata, "role": "metadata_enrichment"},
        }
    )
