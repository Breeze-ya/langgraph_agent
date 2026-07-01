from pathlib import Path
from re import sub
from urllib.error import URLError
from urllib.request import Request, urlopen

from app.cache.cache_keys import pdf_cache_key
from app.cache.sqlite_cache import get_cache, set_cache
from app.graph.state import AgentState
from app.tools.pdf_parse_tool import parse_pdf_text


REMOTE_PDF_DIR = Path("data") / "papers" / "remote"


def attach_remote_fulltexts(state: AgentState) -> AgentState:
    parsed_papers = dict(state.get("parsed_papers", {}))
    parsed_paper_pages = dict(state.get("parsed_paper_pages", {}))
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
            failed_paper = _failed_fulltext_paper(paper, error)
            evidence_levels[paper_id] = failed_paper["evidence_level"]
            fulltext_required_papers.append(failed_paper)
            updated_papers.append(failed_paper)
            continue

        if not _should_fetch_remote_pdf(paper, parsed_papers):
            updated_papers.append(paper)
            continue

        download_result = _download_from_candidates(paper, paper_id)
        if not download_result["ok"]:
            warnings.append(download_result["error"])
            failed_paper = _failed_fulltext_paper(paper, download_result["error"])
            evidence_levels[paper_id] = failed_paper["evidence_level"]
            fulltext_required_papers.append(failed_paper)
            updated_papers.append(failed_paper)
            continue

        parse_result = parse_pdf_text(download_result["path"], paper_id=paper_id)
        if parse_result.status == "failed":
            error = parse_result.error or f"远程 PDF 解析失败：{download_result['url']}"
            warnings.append(error)
            failed_paper = _failed_fulltext_paper(paper, error)
            evidence_levels[paper_id] = failed_paper["evidence_level"]
            fulltext_required_papers.append(failed_paper)
            updated_papers.append(failed_paper)
            continue

        parsed_papers[paper_id] = parse_result.result.get("text", "")
        parsed_paper_pages[paper_id] = parse_result.result.get("pages", [])
        evidence_levels[paper_id] = "full_text"
        updated_papers.append(
            {
                **paper,
                "pdf_url": download_result["url"],
                "local_pdf_path": download_result["path"],
                "fulltext_available": True,
                "evidence_level": "full_text",
            }
        )

    return {
        "parsed_papers": parsed_papers,
        "parsed_paper_pages": parsed_paper_pages,
        "evidence_levels": evidence_levels,
        "selected_papers": updated_papers,
        "reading_warnings": warnings,
        "fulltext_required_papers": fulltext_required_papers,
    }


def download_remote_pdf(pdf_url: str, paper_id: str) -> dict:
    if not pdf_url:
        return {"ok": False, "error": f"{paper_id} 没有 pdf_url，无法下载全文。"}

    cache_key = pdf_cache_key(paper_id, pdf_url)
    cached = get_cache(cache_key)
    if isinstance(cached, dict):
        cached_path = Path(str(cached.get("path") or ""))
        if (
            cached_path.exists()
            and cached_path.stat().st_size > 0
            and cached_path.parent.resolve() == REMOTE_PDF_DIR.resolve()
        ):
            return {**cached, "cache_hit": True}

    REMOTE_PDF_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REMOTE_PDF_DIR / f"{_safe_filename(paper_id)}.pdf"
    if output_path.exists() and output_path.stat().st_size > 0:
        result = {"ok": True, "path": str(output_path), "url": pdf_url}
        set_cache(cache_key, "pdf_download", result)
        return {**result, "cache_hit": True}

    request = Request(
        pdf_url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; langgraph-paper-survey-agent/0.1)",
            "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.1",
        },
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
    result = {"ok": True, "path": str(output_path), "url": pdf_url}
    set_cache(cache_key, "pdf_download", result)
    return {**result, "cache_hit": False}


def _download_from_candidates(paper: dict, paper_id: str) -> dict:
    candidates = []
    for url in [paper.get("pdf_url"), *(paper.get("pdf_urls") or [])]:
        if url and url not in candidates:
            candidates.append(url)

    errors = []
    for pdf_url in candidates[:3]:
        result = download_remote_pdf(pdf_url, paper_id)
        if result["ok"]:
            return result
        errors.append(result["error"])
    return {
        "ok": False,
        "error": "；".join(errors)
        if errors
        else f"{paper_id} 没有 pdf_url，无法下载全文。",
    }


def _should_fetch_remote_pdf(paper: dict, parsed_papers: dict[str, str]) -> bool:
    paper_id = paper.get("paper_id", "")
    return bool(
        paper_id
        and _pdf_candidates(paper)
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
        and not _pdf_candidates(paper)
    )


def _pdf_candidates(paper: dict) -> list[str]:
    return [
        url
        for url in [paper.get("pdf_url"), *(paper.get("pdf_urls") or [])]
        if url
    ]


def _failed_fulltext_paper(paper: dict, error: str) -> dict:
    fallback_level = "abstract_only" if paper.get("abstract") else "metadata_only"
    return {
        **paper,
        "fulltext_available": False,
        "evidence_level": fallback_level,
        "fulltext_error": error,
    }


def _safe_filename(value: str) -> str:
    cleaned = sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return cleaned[:120] or "remote_pdf"
