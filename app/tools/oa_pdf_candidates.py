from urllib.parse import urlparse


def openalex_pdf_candidates(work: dict) -> list[str]:
    locations = [
        work.get("best_oa_location"),
        work.get("primary_location"),
        *(work.get("locations") or []),
    ]
    urls = [
        location.get("pdf_url")
        for location in locations
        if isinstance(location, dict)
    ]

    oa_url = (work.get("open_access") or {}).get("oa_url")
    if _looks_like_pdf_url(oa_url):
        urls.append(oa_url)
    return _unique_urls(urls)


def unpaywall_pdf_candidates(data: dict) -> list[str]:
    locations = [data.get("best_oa_location"), *(data.get("oa_locations") or [])]
    return _unique_urls(
        location.get("url_for_pdf")
        for location in locations
        if isinstance(location, dict)
    )


def _unique_urls(urls) -> list[str]:
    unique = []
    for url in urls:
        normalized = str(url or "").strip()
        if normalized and normalized not in unique:
            unique.append(normalized)
    return unique


def _looks_like_pdf_url(url: str | None) -> bool:
    if not url:
        return False
    path = urlparse(url).path.lower().rstrip("/")
    return path.endswith(".pdf") or path.endswith("/pdf")
