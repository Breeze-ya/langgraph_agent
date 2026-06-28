from app.tools.schemas import Paper


def _authors_gbt7714(authors: list[str]) -> str:
    return ", ".join(authors[:3]) if authors else "佚名"


def _authors_apa(authors: list[str]) -> str:
    if not authors:
        return "Anonymous"
    if len(authors) == 1:
        return authors[0]
    if len(authors) == 2:
        return f"{authors[0]} & {authors[1]}"
    return f"{authors[0]} et al."


def format_citation(paper: Paper, style: str = "gbt7714") -> str:
    normalized_style = style.strip().lower()
    year = paper.year or "n.d."
    url_or_doi = paper.doi or paper.url or paper.pdf_url or ""

    if normalized_style == "apa":
        suffix = f" {url_or_doi}" if url_or_doi else ""
        return f"{_authors_apa(paper.authors)}. ({year}). {paper.title}.{suffix}"

    if normalized_style == "ieee":
        authors = ", ".join(paper.authors) if paper.authors else "Anonymous"
        suffix = f", {url_or_doi}" if url_or_doi else ""
        return f"{authors}, \"{paper.title},\" {paper.source}, {year}{suffix}."

    if normalized_style != "gbt7714":
        raise ValueError(f"暂不支持引用格式：{style}")

    suffix = f". {url_or_doi}" if url_or_doi else ""
    return f"{_authors_gbt7714(paper.authors)}. {paper.title}[J]. {paper.source}, {year}{suffix}."
