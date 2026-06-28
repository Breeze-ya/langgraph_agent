from socket import timeout as SocketTimeout
from time import sleep
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

from app.tools.schemas import Paper, ToolResult


ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom"}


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
        fulltext_available=bool(pdf_url),
        evidence_level="full_text" if pdf_url else "abstract_only",
    )


def search_arxiv(query: str, max_results: int = 5, retries: int = 2) -> ToolResult:
    params = urlencode(
        {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": min(max_results, 5),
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

    for attempt in range(1, retries + 1):
        try:
            with urlopen(request, timeout=15) as response:
                payload = response.read()
            root = ET.fromstring(payload)
            break
        except (URLError, TimeoutError, SocketTimeout, ET.ParseError) as exc:
            if attempt < retries:
                sleep(1.5 * attempt)
                continue
            return ToolResult(
                tool_name="arxiv_search_tool",
                status="failed",
                result=[],
                error=f"arXiv 请求失败或超时：{exc}",
                metadata={
                    "error_type": "network_error",
                    "query": query,
                    "attempts": attempt,
                },
            )

    papers = [_entry_to_paper(entry) for entry in root.findall("atom:entry", ARXIV_NS)]
    return ToolResult(
        tool_name="arxiv_search_tool",
        status="success",
        result=[paper.model_dump() for paper in papers],
        metadata={"query": query, "max_results": min(max_results, 5)},
    )
