import asyncio
import re
from socket import timeout as SocketTimeout
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

import httpx

from app.tools.arxiv_cache import load_cached_results, save_cached_results
from app.tools.schemas import Paper, ToolResult


ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom"}
ARXIV_REQUEST_TIMEOUT_SECONDS = 20
ARXIV_RETRY_DELAY_SECONDS = 3
ARXIV_MAX_RESULTS = 50


def _entry_to_paper(entry: ET.Element) -> Paper:
    title = " ".join((entry.findtext("atom:title", "", ARXIV_NS) or "").split())
    abstract = " ".join((entry.findtext("atom:summary", "", ARXIV_NS) or "").split())
    url = entry.findtext("atom:id", "", ARXIV_NS) or None
    arxiv_id = url.rsplit("/", 1)[-1] if url else None
    authors = [
        author.findtext("atom:name", "", ARXIV_NS)
        for author in entry.findall("atom:author", ARXIV_NS)
    ]
    year_text = entry.findtext("atom:published", "", ARXIV_NS)
    year = int(year_text[:4]) if year_text[:4].isdigit() else None
    pdf_url = None
    for link in entry.findall("atom:link", ARXIV_NS):
        if link.attrib.get("title") == "pdf":
            pdf_url = link.attrib.get("href")

    return Paper(
        paper_id=f"arxiv:{arxiv_id or title}",
        title=title,
        authors=[author for author in authors if author],
        year=year,
        abstract=abstract or None,
        arxiv_id=arxiv_id,
        source="arxiv",
        url=url,
        pdf_url=pdf_url,
        pdf_urls=[pdf_url] if pdf_url else [],
        fulltext_available=False,
        evidence_level="abstract_only" if abstract else "metadata_only",
    )


def search_arxiv(
    query: str,
    max_results: int = 5,
    retries: int = 2,
    use_cache: bool = True,
) -> ToolResult:
    return _search_arxiv(
        search_query=f"all:{query}",
        max_results=max_results,
        retries=retries,
        metadata={"query": query},
        use_cache=use_cache,
    )


def search_arxiv_queries(
    queries: list[str],
    max_results: int = 20,
    retries: int = 2,
    use_cache: bool = True,
) -> ToolResult:
    normalized_queries = _unique_queries(queries)
    if not normalized_queries:
        return ToolResult(
            tool_name="arxiv_search_tool",
            status="failed",
            result=[],
            error="arXiv 合并检索缺少有效检索式。",
            metadata={"error_type": "invalid_query", "queries": []},
        )

    search_query = " OR ".join(
        _query_expression(query) for query in normalized_queries
    )
    return _search_arxiv(
        search_query=search_query,
        max_results=max_results,
        retries=retries,
        metadata={"queries": normalized_queries, "batched": True},
        use_cache=use_cache,
    )


async def search_arxiv_queries_async(
    queries: list[str],
    max_results: int = 20,
    retries: int = 2,
    use_cache: bool = True,
    client: httpx.AsyncClient | None = None,
) -> ToolResult:
    """通过原生异步 HTTP 合并检索多条 arXiv 查询。"""
    normalized_queries = _unique_queries(queries)
    if not normalized_queries:
        return ToolResult(
            tool_name="arxiv_search_tool",
            status="failed",
            result=[],
            error="arXiv 合并检索缺少有效检索式。",
            metadata={"error_type": "invalid_query", "queries": []},
        )

    search_query = " OR ".join(_query_expression(query) for query in normalized_queries)
    result_limit = max(1, min(max_results, ARXIV_MAX_RESULTS))
    metadata = {"queries": normalized_queries, "batched": True}
    if use_cache:
        cached = load_cached_results(search_query, result_limit)
        if cached is not None:
            return ToolResult(
                tool_name="arxiv_search_tool",
                status="success",
                result=cached,
                metadata={
                    **metadata,
                    "max_results": result_limit,
                    "cache_hit": True,
                    "attempts": 0,
                    "transport": "httpx_async",
                },
            )

    owns_client = client is None
    active_client = client or httpx.AsyncClient(
        timeout=httpx.Timeout(ARXIV_REQUEST_TIMEOUT_SECONDS),
        follow_redirects=True,
        headers={"User-Agent": "langgraph-paper-survey-agent/0.1"},
    )
    params = {
        "search_query": search_query,
        "start": 0,
        "max_results": result_limit,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    total_attempts = max(1, retries)
    try:
        for attempt in range(1, total_attempts + 1):
            try:
                response = await active_client.get(ARXIV_API_URL, params=params)
                response.raise_for_status()
                root = ET.fromstring(response.content)
                break
            except httpx.HTTPStatusError as exc:
                if attempt < total_attempts:
                    await asyncio.sleep(_async_retry_delay(attempt, exc.response))
                    continue
                return _failed_async_result(exc, metadata, attempt)
            except (httpx.HTTPError, ET.ParseError) as exc:
                if attempt < total_attempts:
                    await asyncio.sleep(ARXIV_RETRY_DELAY_SECONDS * attempt)
                    continue
                return _failed_async_result(exc, metadata, attempt)
    finally:
        if owns_client:
            await active_client.aclose()

    papers = [_entry_to_paper(entry) for entry in root.findall("atom:entry", ARXIV_NS)]
    serialized = [paper.model_dump() for paper in papers]
    if use_cache and serialized:
        save_cached_results(search_query, result_limit, serialized)
    return ToolResult(
        tool_name="arxiv_search_tool",
        status="success",
        result=serialized,
        metadata={
            **metadata,
            "max_results": result_limit,
            "cache_hit": False,
            "attempts": attempt,
            "transport": "httpx_async",
        },
    )


def _search_arxiv(
    search_query: str,
    max_results: int,
    retries: int,
    metadata: dict,
    use_cache: bool,
) -> ToolResult:
    result_limit = max(1, min(max_results, ARXIV_MAX_RESULTS))
    if use_cache:
        cached = load_cached_results(search_query, result_limit)
        if cached is not None:
            return ToolResult(
                tool_name="arxiv_search_tool",
                status="success",
                result=cached,
                metadata={
                    **metadata,
                    "max_results": result_limit,
                    "cache_hit": True,
                    "attempts": 0,
                },
            )

    params = urlencode(
        {
            "search_query": search_query,
            "start": 0,
            "max_results": result_limit,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
    )
    url = f"{ARXIV_API_URL}?{params}"
    request = Request(
        url,
        headers={"User-Agent": "langgraph-paper-survey-agent/0.1"},
        method="GET",
    )

    total_attempts = max(1, retries)
    for attempt in range(1, total_attempts + 1):
        try:
            with urlopen(request, timeout=ARXIV_REQUEST_TIMEOUT_SECONDS) as response:
                payload = response.read()
            root = ET.fromstring(payload)
            break
        except HTTPError as exc:
            if attempt < total_attempts:
                sleep(_retry_delay_seconds(attempt, exc))
                continue
            return _failed_result(exc, metadata, attempt)
        except (URLError, TimeoutError, SocketTimeout, ET.ParseError) as exc:
            if attempt < total_attempts:
                sleep(ARXIV_RETRY_DELAY_SECONDS * attempt)
                continue
            return _failed_result(exc, metadata, attempt)

    papers = [_entry_to_paper(entry) for entry in root.findall("atom:entry", ARXIV_NS)]
    serialized_papers = [paper.model_dump() for paper in papers]
    if use_cache and serialized_papers:
        save_cached_results(search_query, result_limit, serialized_papers)
    return ToolResult(
        tool_name="arxiv_search_tool",
        status="success",
        result=serialized_papers,
        metadata={
            **metadata,
            "max_results": result_limit,
            "cache_hit": False,
            "attempts": attempt,
        },
    )


def _unique_queries(queries: list[str]) -> list[str]:
    unique = []
    for query in queries:
        normalized = " ".join(str(query).split())
        if normalized and normalized not in unique:
            unique.append(normalized)
    return unique


def _query_expression(query: str) -> str:
    raw_terms = re.findall(r'"([^"]+)"|([^\s()]+)', query)
    terms = []
    for quoted, token in raw_terms:
        value = (quoted or token).strip().strip('"')
        if not value or value.upper() in {"AND", "OR", "ANDNOT", "NOT"}:
            continue
        value = re.sub(r"^(all|ti|abs|au|cat):", "", value, flags=re.IGNORECASE)
        value = value.strip(" ,;:")
        if value and value not in terms:
            terms.append(value)

    if not terms:
        return f'all:"{query.strip()}"'
    expressions = [
        f'all:"{term}"' if " " in term else f"all:{term}"
        for term in terms[:6]
    ]
    return f"({' AND '.join(expressions)})"


def _retry_delay_seconds(attempt: int, exc: HTTPError) -> int:
    retry_after = exc.headers.get("Retry-After") if exc.headers else None
    try:
        retry_after_seconds = int(retry_after or 0)
    except ValueError:
        retry_after_seconds = 0
    return max(ARXIV_RETRY_DELAY_SECONDS * attempt, retry_after_seconds)


def _failed_result(exc: Exception, metadata: dict, attempts: int) -> ToolResult:
    status_code = exc.code if isinstance(exc, HTTPError) else None
    error_type = "rate_limited" if status_code == 429 else "network_error"
    return ToolResult(
        tool_name="arxiv_search_tool",
        status="failed",
        result=[],
        error=f"arXiv 请求失败或超时：{exc}",
        metadata={
            **metadata,
            "error_type": error_type,
            "http_status": status_code,
            "attempts": attempts,
        },
    )


def _async_retry_delay(attempt: int, response: httpx.Response) -> int:
    try:
        retry_after = int(response.headers.get("Retry-After", "0"))
    except ValueError:
        retry_after = 0
    return max(ARXIV_RETRY_DELAY_SECONDS * attempt, retry_after)


def _failed_async_result(exc: Exception, metadata: dict, attempts: int) -> ToolResult:
    response = exc.response if isinstance(exc, httpx.HTTPStatusError) else None
    status_code = response.status_code if response is not None else None
    error_type = "rate_limited" if status_code == 429 else "network_error"
    return ToolResult(
        tool_name="arxiv_search_tool",
        status="failed",
        result=[],
        error=f"arXiv 异步请求失败或超时：{exc}",
        metadata={
            **metadata,
            "error_type": error_type,
            "http_status": status_code,
            "attempts": attempts,
            "transport": "httpx_async",
        },
    )
