from pathlib import Path
from re import sub
from urllib.error import URLError
from urllib.request import Request, urlopen

from app.graph.state import AgentState
from app.tools.pdf_parse_tool import parse_pdf_text


REMOTE_PDF_DIR = Path("data") / "papers" / "remote"


def attach_remote_fulltexts(state: AgentState) -> AgentState:
    parsed_papers = dict(state.get("parsed_papers", {}))
    evidence_levels = dict(state.get("evidence_levels", {}))
    selected_papers = list(state.get("selected_papers", []))
    warnings = list(state.get("reading_warnings", []))
    fulltext_required_papers = []

    updated_papers = []
    for paper in selected_papers:
        paper_id = paper.get("paper_id", "")
        if _requires_manual_fulltext(paper, parsed_papers):
            error = f"{paper_id} 未找到可自动下载的开放全文 PDF。"
            warnings.append(error)
            fulltext_required_papers.append(
                {
                    **paper,
                    "fulltext_error": error,
                }
            )
            updated_papers.append(paper)
            continue

        if not _should_fetch_remote_pdf(paper, parsed_papers):
            updated_papers.append(paper)
            continue

        pdf_url = paper.get("pdf_url", "")
        download_result = download_remote_pdf(pdf_url, paper_id)
        if not download_result["ok"]:
            warnings.append(download_result["error"])
            fulltext_required_papers.append(
                {
                    **paper,
                    "fulltext_error": download_result["error"],
                }
            )
            updated_papers.append(paper)
            continue

        parse_result = parse_pdf_text(download_result["path"])
        if parse_result.status == "failed":
            error = parse_result.error or f"远程 PDF 解析失败：{pdf_url}"
            warnings.append(error)
            fulltext_required_papers.append(
                {
                    **paper,
                    "fulltext_error": error,
                }
            )
            updated_papers.append(paper)
            continue

        parsed_papers[paper_id] = parse_result.result.get("text", "")
        evidence_levels[paper_id] = "full_text"
        updated_papers.append(
            {
                **paper,
                "local_pdf_path": download_result["path"],
                "fulltext_available": True,
                "evidence_level": "full_text",
            }
        )

    return {
        "parsed_papers": parsed_papers,
        "evidence_levels": evidence_levels,
        "selected_papers": updated_papers,
        "reading_warnings": warnings,
        "fulltext_required_papers": fulltext_required_papers,
    }


def download_remote_pdf(pdf_url: str, paper_id: str) -> dict:
    if not pdf_url:
        return {"ok": False, "error": f"{paper_id} 没有 pdf_url，无法下载全文。"}

    REMOTE_PDF_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REMOTE_PDF_DIR / f"{_safe_filename(paper_id)}.pdf"
    if output_path.exists() and output_path.stat().st_size > 0:
        return {"ok": True, "path": str(output_path)}

    request = Request(
        pdf_url,
        headers={"User-Agent": "langgraph-paper-survey-agent/0.1"},
        method="GET",
    )
    try:
        with urlopen(request, timeout=30) as response:
            payload = response.read()
    except (URLError, TimeoutError, OSError) as exc:
        return {
            "ok": False,
            "error": f"{paper_id} 远程 PDF 下载失败：{exc}",
        }

    if not payload.startswith(b"%PDF"):
        return {
            "ok": False,
            "error": f"{paper_id} 的 pdf_url 未返回有效 PDF：{pdf_url}",
        }

    output_path.write_bytes(payload)
    return {"ok": True, "path": str(output_path)}


def _should_fetch_remote_pdf(paper: dict, parsed_papers: dict[str, str]) -> bool:
    paper_id = paper.get("paper_id", "")
    return bool(
        paper_id
        and paper.get("pdf_url")
        and not paper.get("local_pdf_path")
        and paper_id not in parsed_papers
    )


def _requires_manual_fulltext(paper: dict, parsed_papers: dict[str, str]) -> bool:
    paper_id = paper.get("paper_id", "")
    return bool(
        paper_id
        and paper.get("source") in {"arxiv", "openalex"}
        and not paper.get("local_pdf_path")
        and paper_id not in parsed_papers
        and not paper.get("pdf_url")
    )


def _safe_filename(value: str) -> str:
    cleaned = sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return cleaned[:120] or "remote_pdf"
