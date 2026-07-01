from pathlib import Path

from chromadb import Documents, EmbeddingFunction, Embeddings

from app.memory.long_term import (
    build_memory_candidates,
    save_memory_candidates,
    save_user_preference,
    search_long_term_memory,
)
from app.memory.vector_index import ChromaMemoryIndex


class SemanticTestEmbedding(EmbeddingFunction[Documents]):
    def __init__(self) -> None:
        pass

    def __call__(self, input: Documents) -> Embeddings:
        return [self._embed(text) for text in input]

    @staticmethod
    def _embed(text: str) -> list[float]:
        normalized = text.lower()
        if any(
            term in normalized
            for term in ("rag", "retrieval-augmented", "检索增强生成")
        ):
            return [1.0, 0.0, 0.0]
        return [0.0, 1.0, 0.0]

    @staticmethod
    def name() -> str:
        return "semantic-test-embedding"

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config: dict) -> "SemanticTestEmbedding":
        return SemanticTestEmbedding()


class TopicIsolationEmbedding(EmbeddingFunction[Documents]):
    """模拟正文相关、但主题本身不相关的误召回。"""

    def __init__(self) -> None:
        pass

    def __call__(self, input: Documents) -> Embeddings:
        return [self._embed(text) for text in input]

    @staticmethod
    def _embed(text: str) -> list[float]:
        normalized = text.strip().lower()
        if normalized in {"agent", "fault diagnosis"}:
            return [0.0, 1.0, 0.0]
        if "rag" in normalized:
            return [0.0, 0.0, 1.0]
        if "deep learning" in normalized:
            return [1.0, 0.0, 0.0]
        return [0.0, 1.0, 0.0]

    @staticmethod
    def name() -> str:
        return "topic-isolation-embedding"

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config: dict) -> "TopicIsolationEmbedding":
        return TopicIsolationEmbedding()


class BrokenVectorIndex:
    def upsert(self, records):
        raise RuntimeError("vector index unavailable")

    def count(self):
        raise RuntimeError("vector index unavailable")

    def query(self, topic, top_k=8, max_distance=0.75):
        raise RuntimeError("vector index unavailable")


def _preference_candidates() -> list[dict]:
    return build_memory_candidates(
        {
            "research_topic": "RAG evaluation",
            "user_keywords": ["retrieval-augmented generation", "benchmark"],
            "year_range": {"start": 2020, "end": 2026},
            "citation_style": "gbt7714",
        }
    )


def test_chroma_semantic_match_is_hydrated_from_sqlite(tmp_path: Path):
    db_path = tmp_path / "memory.db"
    index = ChromaMemoryIndex(
        persist_path=tmp_path / "chroma",
        embedding_function=SemanticTestEmbedding(),
    )

    save_result = save_memory_candidates(
        _preference_candidates(),
        db_path=db_path,
        vector_index=index,
    )
    save_user_preference(
        {
            "topic": "RAG evaluation",
            "keywords": ["sqlite-authoritative"],
            "citation_style": "apa",
        },
        db_path=db_path,
    )
    search_result = search_long_term_memory(
        "检索增强生成的评测方法",
        db_path=db_path,
        vector_index=index,
        max_distance=0.2,
    )

    assert save_result.sqlite_saved_count == 1
    assert save_result.chroma_indexed_count == 1
    assert search_result.semantic_match_count == 1
    assert "RAG evaluation" in search_result.context
    assert "sqlite-authoritative" in search_result.context
    assert "引用格式=apa" in search_result.context


def test_chroma_failure_keeps_sqlite_as_available_source(tmp_path: Path):
    db_path = tmp_path / "memory.db"
    save_result = save_memory_candidates(
        _preference_candidates(),
        db_path=db_path,
        vector_index=BrokenVectorIndex(),
    )
    search_result = search_long_term_memory(
        "RAG evaluation",
        db_path=db_path,
        vector_index=BrokenVectorIndex(),
    )

    assert save_result.sqlite_saved_count == 1
    assert save_result.chroma_indexed_count == 0
    assert save_result.warnings
    assert "RAG evaluation" in search_result.context
    assert "回退 SQLite" in search_result.warnings[0]


def test_report_content_match_does_not_trigger_unrelated_research_history(
    tmp_path: Path,
):
    db_path = tmp_path / "memory.db"
    index = ChromaMemoryIndex(
        persist_path=tmp_path / "chroma",
        embedding_function=TopicIsolationEmbedding(),
    )
    save_memory_candidates(
        [
            {
                "memory_type": "survey_report",
                "payload": {
                    "topic": "agent",
                    "report": "A report containing deep learning methods.",
                },
            },
            {
                "memory_type": "survey_report",
                "payload": {
                    "topic": "fault diagnosis",
                    "report": "Another deep learning application report.",
                },
            },
        ],
        db_path=db_path,
        vector_index=index,
    )

    result = search_long_term_memory(
        "deep learning",
        db_path=db_path,
        vector_index=index,
        max_distance=0.2,
    )

    assert result.semantic_match_count == 2
    assert "已有综述报告" in result.context
    assert result.matched_research == []


def test_related_topic_still_triggers_research_history(tmp_path: Path):
    db_path = tmp_path / "memory.db"
    index = ChromaMemoryIndex(
        persist_path=tmp_path / "chroma",
        embedding_function=TopicIsolationEmbedding(),
    )
    save_memory_candidates(
        [
            {
                "memory_type": "survey_report",
                "payload": {
                    "topic": "RAG evaluation",
                    "report": "Historical RAG evaluation report.",
                },
            }
        ],
        db_path=db_path,
        vector_index=index,
    )

    result = search_long_term_memory(
        "RAG metrics",
        db_path=db_path,
        vector_index=index,
        max_distance=0.2,
    )

    assert len(result.matched_research) == 1
    assert result.matched_research[0]["topic"] == "RAG evaluation"
    assert result.matched_research[0]["distance"] == 0.0
