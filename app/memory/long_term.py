from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.graph.state import AgentState
from app.memory.hybrid_store import HybridLongTermMemoryStore
from app.memory.long_term_repository import DEFAULT_MEMORY_DB, LongTermMemoryStore
from app.memory.privacy import clean_memory_text, unique_clean_strings
from app.memory.schemas import (
    LongTermMemoryCandidate,
    MemorySaveResult,
    MemorySearchResult,
    PaperMemory,
    SurveyReportMemory,
    SurveyTemplateMemory,
    UserPreferenceMemory,
)


def build_memory_candidates(state: AgentState) -> list[dict[str, Any]]:
    topic = clean_memory_text(state.get("research_topic", ""))
    if not topic or state.get("error"):
        return []

    year_range = state.get("year_range", {})
    keywords = state.get("user_keywords") or state.get("search_queries", [])
    candidates: list[dict[str, Any]] = [
        _candidate(
            "user_preference",
            UserPreferenceMemory(
                topic=topic,
                keywords=unique_clean_strings(keywords),
                year_start=year_range.get("start"),
                year_end=year_range.get("end"),
                citation_style=state.get("citation_style", "gbt7714"),
            ).model_dump(),
        )
    ]

    selected_lookup = {
        paper.get("paper_id"): paper
        for paper in state.get("selected_papers", [])
        if paper.get("paper_id")
    }
    for note in state.get("reading_notes", []):
        paper = selected_lookup.get(note.get("paper_id"), note)
        paper_candidate = _paper_candidate("read_paper", topic, paper)
        if paper_candidate:
            candidates.append(paper_candidate)

    for paper in state.get("selected_papers", []):
        paper_candidate = _paper_candidate("core_paper", topic, paper)
        if paper_candidate:
            candidates.append(paper_candidate)

    draft_outline = clean_memory_text(state.get("draft_outline", ""))
    if draft_outline:
        candidates.append(
            _candidate(
                "survey_template",
                SurveyTemplateMemory(topic=topic, structure=draft_outline).model_dump(),
            )
        )
    final_report = clean_memory_text(state.get("final_report", ""))
    if final_report:
        candidates.append(
            _candidate(
                "survey_report",
                SurveyReportMemory(topic=topic, report=final_report).model_dump(),
            )
        )
    return candidates


def save_memory_candidates(
    candidates: list[dict[str, Any]],
    db_path: str | Path = DEFAULT_MEMORY_DB,
    chroma_path: str | Path | None = None,
    vector_index: Any | None = None,
    use_vector: bool = True,
) -> MemorySaveResult:
    return HybridLongTermMemoryStore(
        sqlite_path=db_path,
        chroma_path=chroma_path,
        vector_index=vector_index,
        use_vector=use_vector,
    ).save_candidates(candidates)


def save_user_preference(
    preference: UserPreferenceMemory | dict,
    db_path: str | Path = DEFAULT_MEMORY_DB,
) -> None:
    LongTermMemoryStore(db_path).save_user_preference(preference)


def save_read_paper(
    paper: PaperMemory | dict,
    db_path: str | Path = DEFAULT_MEMORY_DB,
) -> None:
    LongTermMemoryStore(db_path).save_read_paper(paper)


def search_memory_by_topic(
    topic: str,
    db_path: str | Path = DEFAULT_MEMORY_DB,
    chroma_path: str | Path | None = None,
    vector_index: Any | None = None,
    use_vector: bool = True,
    top_k: int | None = None,
    max_distance: float | None = None,
) -> str:
    return search_long_term_memory(
        topic,
        db_path=db_path,
        chroma_path=chroma_path,
        vector_index=vector_index,
        use_vector=use_vector,
        top_k=top_k,
        max_distance=max_distance,
    ).context


def search_long_term_memory(
    topic: str,
    db_path: str | Path = DEFAULT_MEMORY_DB,
    chroma_path: str | Path | None = None,
    vector_index: Any | None = None,
    use_vector: bool = True,
    top_k: int | None = None,
    max_distance: float | None = None,
) -> MemorySearchResult:
    return HybridLongTermMemoryStore(
        sqlite_path=db_path,
        chroma_path=chroma_path,
        vector_index=vector_index,
        use_vector=use_vector,
    ).search(topic, top_k=top_k, max_distance=max_distance)


def _paper_candidate(memory_type: str, topic: str, paper: dict) -> dict | None:
    paper_id = clean_memory_text(
        paper.get("paper_id") or paper.get("doi") or paper.get("title") or ""
    )
    title = clean_memory_text(paper.get("title") or "")
    if not paper_id or not title:
        return None
    try:
        payload = PaperMemory(
            paper_id=paper_id,
            topic=topic,
            title=title,
            doi=paper.get("doi"),
            arxiv_id=paper.get("arxiv_id"),
            authors=paper.get("authors") or [],
            year=paper.get("year"),
            evidence_level=paper.get("evidence_level", "metadata_only"),
        ).model_dump()
        return _candidate(memory_type, payload)
    except ValidationError:
        return None


def _candidate(memory_type: str, payload: dict) -> dict:
    return LongTermMemoryCandidate(
        memory_type=memory_type,
        payload=payload,
    ).model_dump()
