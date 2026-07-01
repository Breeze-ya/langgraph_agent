import re

from app.tools.schemas import Paper


def _normalize_identifier(value: str | None) -> str | None:
    if not value:
        return None
    return value.strip().lower()


def _normalize_title(title: str) -> str:
    cleaned = re.sub(r"[^\w\s]", " ", title.lower())
    return " ".join(cleaned.split())


def _dedup_keys(paper: Paper) -> list[str]:
    keys: list[str] = []
    doi = _normalize_identifier(paper.doi)
    arxiv_id = _normalize_identifier(paper.arxiv_id)
    title = _normalize_title(paper.title)
    if doi:
        keys.append(f"doi:{doi}")
    if arxiv_id:
        keys.append(f"arxiv:{arxiv_id}")
    if title:
        keys.append(f"title:{title}")
    return keys


def _field_completeness_score(paper: Paper) -> int:
    data = paper.model_dump()
    score = 0
    for value in data.values():
        if isinstance(value, list):
            score += int(bool(value))
        elif isinstance(value, bool):
            score += int(value)
        elif value not in (None, "", 0, 0.0):
            score += 1
    return score


def _merge_papers(preferred: Paper, fallback: Paper) -> Paper:
    preferred_data = preferred.model_dump()
    fallback_data = fallback.model_dump()
    for key, value in fallback_data.items():
        if preferred_data.get(key) in (None, "", [], 0, 0.0) and value not in (
            None,
            "",
            [],
        ):
            preferred_data[key] = value
    return Paper(**preferred_data)


def dedup_papers(papers: list[Paper]) -> list[Paper]:
    deduped: list[Paper] = []
    key_to_index: dict[str, int] = {}

    for paper in papers:
        keys = _dedup_keys(paper)
        matched_indexes = {key_to_index[key] for key in keys if key in key_to_index}
        if not matched_indexes:
            key_to_index.update({key: len(deduped) for key in keys})
            deduped.append(paper)
            continue

        index = min(matched_indexes)
        current = deduped[index]
        if paper.local_library and not current.local_library:
            merged = _merge_papers(paper, current)
        elif current.local_library and not paper.local_library:
            merged = _merge_papers(current, paper)
        elif _field_completeness_score(paper) > _field_completeness_score(current):
            merged = _merge_papers(paper, current)
        else:
            merged = _merge_papers(current, paper)

        deduped[index] = merged
        for key in keys + _dedup_keys(merged):
            key_to_index[key] = index

    return deduped
