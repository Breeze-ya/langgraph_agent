import asyncio
import inspect
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable

import httpx

from app.cache.cache_keys import search_cache_key, unpaywall_cache_key
from app.cache.sqlite_cache import get_cache, set_cache
from app.tools.arxiv_search_tool import search_arxiv_queries_async
from app.tools.openalex_metadata import (
    apply_openalex_metadata,
    select_openalex_metadata,
)
from app.tools.openalex_search_tool import lookup_openalex_metadata_async
from app.tools.schemas import ToolResult
from app.tools.unpaywall_tool import check_unpaywall_access_async


async def search_all_sources_async(
    query: str | list[str],
    max_results: int = 10,
    sources: Iterable[str] | None = None,
    arxiv_search=search_arxiv_queries_async,
    openalex_search=lookup_openalex_metadata_async,
    unpaywall_lookup=check_unpaywall_access_async,
    client: httpx.AsyncClient | None = None,
    enable_openalex_metadata: bool = True,
) -> dict:
    """只从 arXiv 检索候选，再用 OpenAlex 和 Unpaywall 补充信息。"""
    owns_client = client is None
    active_client = client or httpx.AsyncClient(
        timeout=httpx.Timeout(25),
        follow_redirects=True,
        headers={"User-Agent": "langgraph-paper-survey-agent/0.1"},
        limits=httpx.Limits(max_connections=30, max_keepalive_connections=15),
    )
    try:
        return await _search_with_client(
            query=query,
            max_results=max_results,
            sources=sources,
            arxiv_search=arxiv_search,
            openalex_search=openalex_search,
            unpaywall_lookup=unpaywall_lookup,
            client=active_client,
            enable_openalex_metadata=enable_openalex_metadata,
        )
    finally:
        if owns_client:
            await active_client.aclose()


async def enrich_with_unpaywall_async(
    papers: list[dict],
    client: httpx.AsyncClient | None = None,
) -> list[dict]:
    owns_client = client is None
    active_client = client or httpx.AsyncClient(
        timeout=httpx.Timeout(20),
        follow_redirects=True,
        headers={"User-Agent": "langgraph-paper-survey-agent/0.1"},
    )
    try:
        enriched, _, _ = await _enrich_with_unpaywall(
            papers,
            check_unpaywall_access_async,
            use_cache=True,
            client=active_client,
        )
        return enriched
    finally:
        if owns_client:
            await active_client.aclose()


def run_search_all_sources(
    query: str | list[str],
    max_results: int = 10,
    sources: Iterable[str] | None = None,
    arxiv_search=search_arxiv_queries_async,
    openalex_search=lookup_openalex_metadata_async,
    unpaywall_lookup=check_unpaywall_access_async,
    enable_openalex_metadata: bool = True,
) -> dict:
    coroutine_factory = lambda: search_all_sources_async(
        query=query,
        max_results=max_results,
        sources=sources,
        arxiv_search=arxiv_search,
        openalex_search=openalex_search,
        unpaywall_lookup=unpaywall_lookup,
        enable_openalex_metadata=enable_openalex_metadata,
    )
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine_factory())

    # 仅兼容“同步函数中已经存在事件循环”的宿主环境；正常 Streamlit 路径不会进入这里。
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(lambda: asyncio.run(coroutine_factory())).result()


async def _search_with_client(
    query: str | list[str],
    max_results: int,
    sources: Iterable[str] | None,
    arxiv_search,
    openalex_search,
    unpaywall_lookup,
    client: httpx.AsyncClient,
    enable_openalex_metadata: bool,
) -> dict:
    queries = _queries(query)
    # sources 参数仅为兼容旧 checkpoint 保留；候选来源现在强制为 arXiv。
    _ = sources
    combined = " OR ".join(queries)
    errors: list[dict] = []
    tool_results: list[dict] = []
    try:
        result = await _cached_tool_call(
            "arxiv",
            combined,
            max_results,
            arxiv_search,
            queries,
            max_results,
            use_cache=arxiv_search is search_arxiv_queries_async,
            client=client,
        )
    except Exception as exc:
        result = None
        errors.append(_error("arxiv", "execution_error", str(exc), combined))

    papers: list[dict] = []
    if result is not None:
        tool_results.append(_tool_result_summary(result))
        if result.status == "success":
            papers = [{**paper, "source": "arxiv"} for paper in result.result]
        else:
            errors.append(
                _error(
                    "arxiv",
                    result.metadata.get("error_type", "tool_error"),
                    result.error or "arXiv 检索失败",
                    combined,
                )
            )

    if enable_openalex_metadata:
        enriched, openalex_errors, openalex_results = await _enrich_with_openalex_metadata(
            papers,
            openalex_search,
            use_cache=openalex_search is lookup_openalex_metadata_async,
            client=client,
        )
    else:
        enriched, openalex_errors, openalex_results = papers, [], []
    errors.extend(openalex_errors)
    tool_results.extend(openalex_results)

    enriched, unpaywall_errors, unpaywall_results = await _enrich_with_unpaywall(
        enriched,
        unpaywall_lookup,
        use_cache=unpaywall_lookup is check_unpaywall_access_async,
        client=client,
    )
    errors.extend(unpaywall_errors)
    tool_results.extend(unpaywall_results)
    return {
        "query": queries,
        "results": enriched,
        "errors": errors,
        "tool_results": tool_results,
    }


async def _enrich_with_openalex_metadata(
    papers: list[dict],
    openalex_lookup,
    use_cache: bool,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[dict], list[dict], list[dict]]:
    """按 arXiv 标题查询元数据；未严格匹配的 OpenAlex 结果全部丢弃。"""
    jobs = [
        _cached_tool_call(
            "openalex_metadata",
            str(paper.get("title") or ""),
            5,
            openalex_lookup,
            str(paper.get("title") or ""),
            5,
            use_cache=use_cache,
            client=client,
        )
        for paper in papers
        if paper.get("title")
    ]
    indexed_papers = [
        (index, paper)
        for index, paper in enumerate(papers)
        if paper.get("title")
    ]
    raw_results = await asyncio.gather(*jobs, return_exceptions=True)
    enriched = [dict(paper) for paper in papers]
    errors: list[dict] = []
    tool_results: list[dict] = []

    for (index, paper), result in zip(indexed_papers, raw_results):
        title = str(paper.get("title") or "")
        if isinstance(result, Exception):
            errors.append(
                _error("openalex_metadata", "execution_error", str(result), title)
            )
            continue
        tool_results.append(_tool_result_summary(result))
        if result.status != "success":
            errors.append(
                _error(
                    "openalex_metadata",
                    result.metadata.get("error_type", "tool_error"),
                    result.error or "OpenAlex 元数据查询失败",
                    title,
                )
            )
            continue
        metadata = select_openalex_metadata(paper, result.result)
        if metadata:
            enriched[index] = apply_openalex_metadata(paper, metadata)
    return enriched, errors, tool_results


async def _cached_tool_call(
    source: str,
    query: str,
    max_results: int,
    function,
    *args,
    use_cache: bool = True,
    client: httpx.AsyncClient | None = None,
) -> ToolResult:
    key = search_cache_key(source, query, max_results)
    cached = get_cache(key) if use_cache else None
    if isinstance(cached, dict):
        return ToolResult(
            tool_name=cached.get("tool_name", f"{source}_search_tool"),
            status=cached.get("status", "success"),
            result=cached.get("result", []),
            error=cached.get("error"),
            metadata={**cached.get("metadata", {}), "sqlite_cache_hit": True},
        )
    result = await _invoke_tool(function, *args, client=client)
    if use_cache and result.status == "success":
        set_cache(key, f"search_{source}", result.model_dump())
    return result


async def _enrich_with_unpaywall(
    papers: list[dict],
    unpaywall_lookup,
    use_cache: bool,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[dict], list[dict], list[dict]]:
    doi_papers = [(index, paper) for index, paper in enumerate(papers) if paper.get("doi")]
    jobs = [
        _cached_unpaywall(
            paper["doi"],
            unpaywall_lookup,
            use_cache,
            client=client,
        )
        for _, paper in doi_papers
    ]
    raw_results = await asyncio.gather(*jobs, return_exceptions=True)
    enriched = [dict(paper) for paper in papers]
    errors: list[dict] = []
    tool_results: list[dict] = []
    for (index, paper), result in zip(doi_papers, raw_results):
        doi = paper.get("doi", "")
        if isinstance(result, Exception):
            errors.append(_error("unpaywall", "execution_error", str(result), doi))
            continue
        tool_results.append(_tool_result_summary(result))
        if result.status != "success":
            errors.append(
                _error(
                    "unpaywall",
                    result.metadata.get("error_type", "tool_error"),
                    result.error or "开放全文查询失败",
                    doi,
                )
            )
            continue
        enriched[index] = _apply_unpaywall(enriched[index], result.result)
    return enriched, errors, tool_results


async def _cached_unpaywall(
    doi: str,
    lookup,
    use_cache: bool,
    client: httpx.AsyncClient | None = None,
) -> ToolResult:
    key = unpaywall_cache_key(doi)
    cached = get_cache(key) if use_cache else None
    if isinstance(cached, dict):
        payload = cached.get("result", {})
        return ToolResult(
            tool_name="unpaywall_access_tool",
            status=cached.get("status", "success"),
            result={
                "doi": payload.get("doi"),
                "is_oa": bool(payload.get("is_oa", False)),
                "landing_page_url": payload.get("landing_page_url"),
            },
            error=cached.get("error"),
            metadata={
                **cached.get("metadata", {}),
                "role": "access_check",
                "sqlite_cache_hit": True,
            },
        )
    result = await _invoke_tool(lookup, doi, client=client)
    if use_cache and result.status == "success":
        set_cache(key, "unpaywall", result.model_dump())
    return result


async def _invoke_tool(function, *args, client: httpx.AsyncClient | None = None):
    if inspect.iscoroutinefunction(function):
        parameters = inspect.signature(function).parameters
        if "client" in parameters:
            return await function(*args, client=client)
        return await function(*args)
    return await asyncio.to_thread(function, *args)


def _apply_unpaywall(paper: dict, result: dict) -> dict:
    return {
        **paper,
        "is_oa": result.get("is_oa", False),
        "download_allowed": result.get("is_oa", False),
        "oa_url": result.get("landing_page_url"),
        "oa_landing_page_url": result.get("landing_page_url"),
    }


def _queries(query: str | list[str]) -> list[str]:
    values = query if isinstance(query, list) else [query]
    normalized = []
    for value in values:
        item = " ".join(str(value).split())
        if item and item not in normalized:
            normalized.append(item)
    return normalized or [""]


def _error(source: str, error_type: str, message: str, query: str) -> dict:
    return {
        "source": source,
        "error_type": error_type,
        "message": message,
        "query": query,
    }


def _tool_result_summary(result: ToolResult) -> dict:
    return {
        "tool_name": result.tool_name,
        "status": result.status,
        "error": result.error,
        "metadata": result.metadata,
        "result_count": len(result.result)
        if isinstance(result.result, list)
        else int(bool(result.result)),
    }
