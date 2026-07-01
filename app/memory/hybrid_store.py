import os
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.memory.long_term_repository import DEFAULT_MEMORY_DB, LongTermMemoryStore
from app.memory.long_term_reader import LongTermMemoryReader
from app.memory.privacy import sanitize_memory_value
from app.memory.schemas import (
    LongTermMemoryCandidate,
    MemoryReference,
    MemorySaveResult,
    MemorySearchResult,
)
from app.memory.topic_matcher import match_research_topics
from app.memory.vector_index import ChromaMemoryIndex


class HybridLongTermMemoryStore:
    def __init__(
        self,
        sqlite_path: str | Path = DEFAULT_MEMORY_DB,
        chroma_path: str | Path | None = None,
        vector_index: Any | None = None,
        use_vector: bool = True,
    ) -> None:
        self.sqlite_store = LongTermMemoryStore(sqlite_path)
        self.sqlite_reader = LongTermMemoryReader(sqlite_path)
        self.chroma_path = Path(chroma_path or Path(sqlite_path).parent / "chroma")
        self._vector_index = vector_index
        self.use_vector = use_vector

    def save_candidates(self, candidates: list[dict]) -> MemorySaveResult:
        result = MemorySaveResult()
        for raw_candidate in candidates:
            try:
                candidate = LongTermMemoryCandidate.model_validate(raw_candidate)
                self._save_sqlite_candidate(candidate)
                result.sqlite_saved_count += 1
            except (ValidationError, ValueError, TypeError):
                continue

        if result.sqlite_saved_count and self.use_vector:
            try:
                result.chroma_indexed_count = self._index_all_sqlite_records()
            except Exception as exc:
                result.warnings.append(
                    f"Chroma 索引同步失败，SQLite 记忆已保存：{exc}"
                )
        return result

    def search(
        self,
        topic: str,
        top_k: int | None = None,
        max_distance: float | None = None,
    ) -> MemorySearchResult:
        if self.sqlite_reader.count_memory_records() <= 0:
            return MemorySearchResult()

        exact_references = self.sqlite_reader.find_references_by_topic(topic)
        semantic_references: list[MemoryReference] = []
        semantic_topic_matches: list[tuple[str, float]] = []
        warnings: list[str] = []
        if self.use_vector:
            try:
                index = self._get_vector_index()
                if index.count() != self.sqlite_reader.count_memory_records():
                    self._index_all_sqlite_records()
                semantic_references = index.query(
                    topic,
                    top_k=top_k or _env_int("CHROMA_MEMORY_TOP_K", 8),
                    max_distance=max_distance
                    if max_distance is not None
                    else _env_float("CHROMA_MEMORY_MAX_DISTANCE", 0.75),
                )
                semantic_topic_matches = match_research_topics(
                    topic,
                    self.sqlite_reader.list_research_topics(),
                    index.embedding_function,
                    top_k=_env_int("CHROMA_RESEARCH_TOPIC_TOP_K", 3),
                    max_distance=_env_float(
                        "CHROMA_RESEARCH_TOPIC_MAX_DISTANCE",
                        0.45,
                    ),
                )
            except Exception as exc:
                warnings.append(
                    f"Chroma 语义检索不可用，已回退 SQLite 文本匹配：{exc}"
                )

        references = _merge_references(exact_references, semantic_references)
        context = self.sqlite_reader.context_from_references(topic, references)
        matched_research = self.sqlite_reader.research_history_from_topics(
            _merge_topic_matches(exact_references, semantic_topic_matches)
        )
        return MemorySearchResult(
            context=context,
            matched_count=len(references),
            semantic_match_count=len(semantic_references),
            matched_research=matched_research,
            warnings=warnings,
        )

    def _get_vector_index(self):
        if self._vector_index is None:
            self._vector_index = ChromaMemoryIndex(self.chroma_path)
        return self._vector_index

    def _index_all_sqlite_records(self) -> int:
        records = self.sqlite_reader.list_index_records()
        return self._get_vector_index().upsert(records)

    def _save_sqlite_candidate(self, candidate: LongTermMemoryCandidate) -> None:
        payload = sanitize_memory_value(candidate.payload)
        if candidate.memory_type == "user_preference":
            self.sqlite_store.save_user_preference(payload)
        elif candidate.memory_type == "read_paper":
            self.sqlite_store.save_read_paper(payload)
        elif candidate.memory_type == "core_paper":
            self.sqlite_store.save_core_paper(payload)
        elif candidate.memory_type == "survey_template":
            self.sqlite_store.save_survey_template(payload)
        elif candidate.memory_type == "survey_report":
            self.sqlite_store.save_survey_report(payload)


def _merge_references(
    exact_references: list[MemoryReference],
    semantic_references: list[MemoryReference],
) -> list[MemoryReference]:
    merged: list[MemoryReference] = []
    seen: set[str] = set()
    for reference in [*exact_references, *semantic_references]:
        if reference.vector_id not in seen:
            merged.append(reference)
            seen.add(reference.vector_id)
    return merged


def _merge_topic_matches(
    exact_references: list[MemoryReference],
    semantic_matches: list[tuple[str, float]],
) -> list[tuple[str, float | None]]:
    merged: list[tuple[str, float | None]] = []
    seen: set[str] = set()
    for reference in exact_references:
        if reference.topic and reference.topic not in seen:
            merged.append((reference.topic, None))
            seen.add(reference.topic)
    for topic, distance in semantic_matches:
        if topic not in seen:
            merged.append((topic, distance))
            seen.add(topic)
    return merged


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default
