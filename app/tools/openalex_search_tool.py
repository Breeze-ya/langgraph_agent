import json
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from app.tools.config_check_tool import check_required_env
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
    open_access = work.get("open_access") or {}
    pdf_url = open_access.get("oa_url")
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
        citation_count=work.get("cited_by_count") or 0,
        fulltext_available=bool(pdf_url),
        evidence_level="full_text" if pdf_url else "metadata_only",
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
