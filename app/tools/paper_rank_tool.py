import math
import re

from app.cache.cache_keys import rerank_cache_key, stable_hash
from app.cache.sqlite_cache import get_cache, set_cache
from app.tools.schemas import Paper


DEFAULT_WEIGHTS = {
    "title_keyword": 3.0,
    "abstract_keyword": 1.2,
    "recent_year": 1.0,
    "citation": 0.6,
    "fulltext": 1.5,
    "local_library": 4.0,
}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def _keyword_score(text: str | None, query_tokens: set[str]) -> float:
    if not text or not query_tokens:
        return 0.0
    text_tokens = set(_tokens(text))
    return float(len(text_tokens & query_tokens))


def _recent_year_score(year: int | None, prefer_recent: bool) -> float:
    if not prefer_recent or year is None:
        return 0.0
    if year >= 2023:
        return 2.0
    if year >= 2020:
        return 1.0
    return 0.0


def _score_paper(
    paper: Paper,
    query: str,
    prefer_recent: bool,
    weights: dict[str, float],
) -> float:
    query_tokens = set(_tokens(query))
    title_score = _keyword_score(paper.title, query_tokens) * weights["title_keyword"]
    abstract_score = (
        _keyword_score(paper.abstract, query_tokens) * weights["abstract_keyword"]
    )
    year_score = _recent_year_score(paper.year, prefer_recent) * weights["recent_year"]
    citation_score = math.log1p(max(paper.citation_count, 0)) * weights["citation"]
    fulltext_score = weights["fulltext"] if paper.fulltext_available or paper.pdf_url else 0
    local_library_score = weights["local_library"] if paper.local_library else 0
    return round(
        title_score
        + abstract_score
        + year_score
        + citation_score
        + fulltext_score
        + local_library_score,
        4,
    )


def rank_papers(
    papers: list[Paper],
    query: str,
    prefer_recent: bool = True,
    weights: dict[str, float] | None = None,
    use_cache: bool = True,
) -> list[Paper]:
    active_weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    model_name = f"deterministic-v1:{stable_hash({'prefer_recent': prefer_recent, 'weights': active_weights})[:12]}"
    cache_key = rerank_cache_key(
        query,
        [paper.model_dump() for paper in papers],
        model_name,
    )
    if use_cache:
        cached = get_cache(cache_key)
        if isinstance(cached, list):
            return [Paper.model_validate(item) for item in cached]
    scored_papers: list[Paper] = []
    for paper in papers:
        scored_papers.append(
            paper.model_copy(
                update={
                    "relevance_score": _score_paper(
                        paper,
                        query=query,
                        prefer_recent=prefer_recent,
                        weights=active_weights,
                    )
                }
            )
        )

    ranked = sorted(
        scored_papers,
        key=lambda paper: (
            paper.local_library,
            paper.relevance_score,
            paper.year or 0,
            paper.citation_count,
        ),
        reverse=True,
    )
    if use_cache:
        set_cache(cache_key, "rerank", [paper.model_dump() for paper in ranked])
    return ranked
