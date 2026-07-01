import re


def select_openalex_metadata(
    arxiv_paper: dict,
    openalex_candidates: list[dict],
) -> dict | None:
    """只选择能与现有 arXiv 论文严格对应的 OpenAlex 元数据。"""
    target_doi = _normalize_doi(arxiv_paper.get("doi"))
    if target_doi:
        for candidate in openalex_candidates:
            if _normalize_doi(candidate.get("doi")) == target_doi:
                return candidate

    target_title = _normalize_title(arxiv_paper.get("title"))
    if not target_title:
        return None
    for candidate in openalex_candidates:
        if _normalize_title(candidate.get("title")) == target_title:
            return candidate
    return None


def apply_openalex_metadata(arxiv_paper: dict, metadata: dict) -> dict:
    """补齐元数据，绝不把 OpenAlex 结果变成候选论文或下载来源。"""
    metadata_sources = list(arxiv_paper.get("metadata_sources") or [])
    if "openalex" not in metadata_sources:
        metadata_sources.append("openalex")

    return {
        **arxiv_paper,
        "authors": arxiv_paper.get("authors") or metadata.get("authors") or [],
        "year": arxiv_paper.get("year") or metadata.get("year"),
        "abstract": arxiv_paper.get("abstract") or metadata.get("abstract"),
        "doi": arxiv_paper.get("doi") or metadata.get("doi"),
        "citation_count": max(
            int(arxiv_paper.get("citation_count") or 0),
            int(metadata.get("citation_count") or 0),
        ),
        "openalex_id": metadata.get("paper_id"),
        "metadata_sources": metadata_sources,
        # 以下字段必须继续由 arXiv 控制，不能被 OpenAlex 覆盖。
        "paper_id": arxiv_paper.get("paper_id"),
        "source": "arxiv",
        "url": arxiv_paper.get("url"),
        "pdf_url": arxiv_paper.get("pdf_url"),
        "pdf_urls": list(arxiv_paper.get("pdf_urls") or []),
    }


def _normalize_doi(value: object) -> str:
    text = str(value or "").strip().lower()
    return text.removeprefix("https://doi.org/").removeprefix("doi:")


def _normalize_title(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())
