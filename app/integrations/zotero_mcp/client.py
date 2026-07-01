import asyncio
from time import perf_counter

from app.integrations.zotero_mcp.cache import (
    FALLBACK_FULLTEXT_CACHE,
    SEARCH_CACHE,
)
from app.integrations.zotero_mcp.parsers import (
    extract_fulltext,
    parse_attachment_paths,
    parse_search_papers,
)
from app.integrations.zotero_mcp.runtime import get_zotero_mcp_runtime
from app.tools.schemas import Paper, ToolResult


SEARCH_TOOL = "zotero_search_items"
ATTACHMENT_PATH_TOOL = "zotero_get_attachment_path"
FULLTEXT_TOOL = "zotero_get_item_fulltext"


def search_zotero_library(
    queries: list[str],
    max_results: int = 20,
) -> ToolResult:
    normalized_queries = _unique_queries(queries)
    if not normalized_queries:
        return ToolResult(
            tool_name="zotero_mcp_search_tool",
            status="failed",
            result=[],
            error="Zotero MCP 检索缺少有效检索式。",
            metadata={"error_type": "invalid_query"},
        )

    result_limit = max(1, max_results)
    cache_key = (tuple(normalized_queries), result_limit)
    cached = SEARCH_CACHE.get(cache_key)
    if isinstance(cached, list):
        return ToolResult(
            tool_name="zotero_mcp_search_tool",
            status="success",
            result=cached,
            metadata={
                "queries": normalized_queries,
                "max_results": result_limit,
                "cache_hit": True,
                "transport": "mcp_stdio_persistent",
            },
        )

    started = perf_counter()
    papers: list[Paper] = []
    seen_keys: set[str] = set()
    attempted_queries: list[str] = []
    for query in normalized_queries:
        attempted_queries.append(query)
        try:
            response = get_zotero_mcp_runtime().call_tool(
                SEARCH_TOOL,
                {
                    "query": query,
                    "qmode": "everything",
                    "item_type": "-attachment",
                    "limit": result_limit,
                },
            )
        except Exception as exc:
            return _failed_result("本地检索", exc, attempted_queries)
        for paper in parse_search_papers(response):
            item_key = str(paper.zotero_item_key or paper.paper_id)
            if item_key in seen_keys:
                continue
            seen_keys.add(item_key)
            papers.append(paper)
            if len(papers) >= result_limit:
                break
        # Zotero 是子串检索；首个有结果的短查询已经提供本地优先候选，
        # 不再为凑满上限继续执行昂贵的 MCP 查询。
        if papers:
            break

    serialized = [paper.model_dump() for paper in papers]
    SEARCH_CACHE.set(cache_key, serialized)
    return ToolResult(
        tool_name="zotero_mcp_search_tool",
        status="success",
        result=serialized,
        metadata={
            "queries": normalized_queries,
            "item_keys": [paper.zotero_item_key for paper in papers],
            "max_results": result_limit,
            "cache_hit": False,
            "duration_ms": round((perf_counter() - started) * 1000, 2),
            "query_attempt_count": len(attempted_queries),
            "transport": "mcp_stdio_persistent",
        },
    )


async def search_zotero_library_async(
    queries: list[str],
    max_results: int = 20,
) -> ToolResult:
    return await asyncio.to_thread(search_zotero_library, queries, max_results)


def fetch_zotero_fulltexts(papers: list[dict]) -> ToolResult:
    zotero_papers = [
        paper
        for paper in papers
        if paper.get("source") == "zotero" and paper.get("zotero_item_key")
    ]
    if not zotero_papers:
        return ToolResult(
            tool_name="zotero_mcp_fulltext_tool",
            status="success",
            result={},
            metadata={"requested": 0, "transport": "mcp_stdio_persistent"},
        )

    started = perf_counter()
    path_calls = [
        (ATTACHMENT_PATH_TOOL, {"item_key": paper["zotero_item_key"]})
        for paper in zotero_papers
    ]
    try:
        path_responses = get_zotero_mcp_runtime().call_tools(path_calls)
    except Exception as exc:
        return _failed_fulltext_result(exc, len(zotero_papers))

    documents: dict[str, dict] = {}
    fallback_papers: list[dict] = []
    for paper, response in zip(zotero_papers, path_responses):
        paper_id = str(paper.get("paper_id") or "")
        attachments = parse_attachment_paths(response)
        pdf_attachment = next(
            (
                item
                for item in attachments
                if item.get("content_type") == "application/pdf"
                or str(item.get("path") or "").lower().endswith(".pdf")
            ),
            None,
        )
        if pdf_attachment:
            documents[paper_id] = {
                "local_pdf_path": pdf_attachment["path"],
                "fulltext": None,
            }
        else:
            fallback_papers.append(paper)

    fallback_calls = []
    fallback_call_papers = []
    for paper in fallback_papers:
        item_key = str(paper.get("zotero_item_key") or "")
        cached = FALLBACK_FULLTEXT_CACHE.get(item_key)
        if isinstance(cached, str):
            documents[str(paper.get("paper_id") or "")] = {
                "local_pdf_path": None,
                "fulltext": cached,
            }
            continue
        fallback_calls.append((FULLTEXT_TOOL, {"item_key": item_key}))
        fallback_call_papers.append(paper)

    errors: list[str] = []
    if fallback_calls:
        try:
            fallback_responses = get_zotero_mcp_runtime().call_tools(fallback_calls)
        except Exception as exc:
            fallback_responses = []
            errors.append(str(exc))
        for paper, response in zip(fallback_call_papers, fallback_responses):
            paper_id = str(paper.get("paper_id") or "")
            item_key = str(paper.get("zotero_item_key") or "")
            fulltext = extract_fulltext(response)
            if fulltext:
                FALLBACK_FULLTEXT_CACHE.set(item_key, fulltext)
                documents[paper_id] = {
                    "local_pdf_path": None,
                    "fulltext": fulltext,
                }
            else:
                errors.append(f"{item_key}: 未找到本地 PDF 或可用全文")

    return ToolResult(
        tool_name="zotero_mcp_fulltext_tool",
        status="success",
        result=documents,
        metadata={
            "requested": len(zotero_papers),
            "loaded": len(documents),
            "local_pdf_count": sum(
                1 for item in documents.values() if item.get("local_pdf_path")
            ),
            "fulltext_fallback_count": sum(
                1 for item in documents.values() if item.get("fulltext")
            ),
            "duration_ms": round((perf_counter() - started) * 1000, 2),
            "errors": errors,
            "transport": "mcp_stdio_persistent",
        },
    )


async def fetch_zotero_fulltexts_async(papers: list[dict]) -> ToolResult:
    return await asyncio.to_thread(fetch_zotero_fulltexts, papers)


def _failed_result(
    stage: str,
    exc: Exception,
    queries: list[str],
) -> ToolResult:
    return ToolResult(
        tool_name="zotero_mcp_search_tool",
        status="failed",
        result=[],
        error=f"Zotero MCP {stage}失败：{exc}",
        metadata={
            "error_type": "mcp_unavailable",
            "queries": queries,
            "transport": "mcp_stdio_persistent",
        },
    )


def _failed_fulltext_result(exc: Exception, requested: int) -> ToolResult:
    return ToolResult(
        tool_name="zotero_mcp_fulltext_tool",
        status="failed",
        result={},
        error=f"Zotero MCP 本地附件定位失败：{exc}",
        metadata={
            "error_type": "mcp_unavailable",
            "requested": requested,
            "transport": "mcp_stdio_persistent",
        },
    )


def _unique_queries(queries: list[str]) -> list[str]:
    unique: list[str] = []
    for query in queries:
        normalized = " ".join(str(query).split())
        if normalized and normalized not in unique:
            unique.append(normalized)
    return unique
