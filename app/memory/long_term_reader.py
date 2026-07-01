import json
import sqlite3
from pathlib import Path

from app.memory.memory_context import (
    format_memory_context,
    topic_parameters,
    topic_query,
)
from app.memory.memory_records import build_index_records, build_references
from app.memory.privacy import clean_memory_text
from app.memory.schemas import MemoryIndexRecord, MemoryReference


class LongTermMemoryReader:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def count_memory_records(self) -> int:
        with self._connect() as conn:
            return sum(
                conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in _TABLES
            )

    def list_index_records(self) -> list[MemoryIndexRecord]:
        with self._connect() as conn:
            rows = [conn.execute(f"SELECT * FROM {table}").fetchall() for table in _TABLES]
        return build_index_records(*rows)

    def find_references_by_topic(self, topic: str) -> list[MemoryReference]:
        normalized_topic = clean_memory_text(topic)
        if not normalized_topic:
            return []
        with self._connect() as conn:
            rows = [
                conn.execute(
                    topic_query(table),
                    topic_parameters(normalized_topic),
                ).fetchall()
                for table in _TABLES
            ]
        return build_references(*rows)

    def context_from_references(
        self,
        topic: str,
        references: list[MemoryReference],
    ) -> str:
        grouped: dict[str, list[tuple]] = {
            "user_preference": [],
            "read_paper": [],
            "core_paper": [],
            "survey_template": [],
            "survey_report": [],
        }
        seen: set[str] = set()
        with self._connect() as conn:
            for reference in references:
                if reference.vector_id in seen:
                    continue
                seen.add(reference.vector_id)
                row = _load_reference_row(conn, reference)
                if row is not None and reference.memory_type in grouped:
                    grouped[reference.memory_type].append(row)
        return format_memory_context(
            clean_memory_text(topic),
            grouped["user_preference"],
            grouped["read_paper"],
            grouped["core_paper"],
            grouped["survey_template"],
            grouped["survey_report"],
        )

    def research_history_from_references(
        self,
        references: list[MemoryReference],
        limit: int = 3,
    ) -> list[dict]:
        topic_matches: list[tuple[str, float | None]] = []
        for reference in references:
            if reference.topic and not any(
                topic == reference.topic for topic, _ in topic_matches
            ):
                topic_matches.append(
                    (reference.topic, _topic_distance(references, reference.topic))
                )
            if len(topic_matches) >= limit:
                break

        return self.research_history_from_topics(topic_matches, limit=limit)

    def research_history_from_topics(
        self,
        topic_matches: list[tuple[str, float | None]],
        limit: int = 3,
    ) -> list[dict]:
        topic_matches = topic_matches[:limit]

        history = []
        with self._connect() as conn:
            for topic, distance in topic_matches:
                core_rows = conn.execute(
                    "SELECT * FROM core_papers WHERE topic = ? ORDER BY created_at DESC",
                    (topic,),
                ).fetchall()
                read_rows = conn.execute(
                    "SELECT * FROM read_papers WHERE topic = ? ORDER BY created_at DESC",
                    (topic,),
                ).fetchall()
                report_row = conn.execute(
                    "SELECT * FROM survey_reports WHERE topic = ?",
                    (topic,),
                ).fetchone()
                template_row = conn.execute(
                    "SELECT * FROM survey_templates WHERE topic = ?",
                    (topic,),
                ).fetchone()
                papers = _paper_history(core_rows or read_rows)
                report = report_row[1] if report_row else ""
                if papers or report:
                    history.append(
                        {
                            "topic": topic,
                            "papers": papers,
                            "report": report,
                            "outline": template_row[1] if template_row else "",
                            "distance": distance,
                        }
                    )
        return history

    def list_research_topics(self) -> list[str]:
        """列出确实有论文或综述报告可供复用的历史主题。"""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT topic FROM core_papers
                UNION
                SELECT topic FROM read_papers
                UNION
                SELECT topic FROM survey_reports
                ORDER BY topic
                """
            ).fetchall()
        return [str(row[0]) for row in rows if row and row[0]]


_TABLES = (
    "user_preferences",
    "read_papers",
    "core_papers",
    "survey_templates",
    "survey_reports",
)


def _load_reference_row(
    conn: sqlite3.Connection,
    reference: MemoryReference,
) -> tuple | None:
    if reference.memory_type == "user_preference":
        return conn.execute(
            "SELECT * FROM user_preferences WHERE topic = ?",
            (reference.record_key,),
        ).fetchone()
    if reference.memory_type == "survey_template":
        return conn.execute(
            "SELECT * FROM survey_templates WHERE topic = ?",
            (reference.record_key,),
        ).fetchone()
    if reference.memory_type == "survey_report":
        return conn.execute(
            "SELECT * FROM survey_reports WHERE topic = ?",
            (reference.record_key,),
        ).fetchone()
    table = {
        "read_paper": "read_papers",
        "core_paper": "core_papers",
    }.get(reference.memory_type)
    if not table:
        return None
    return conn.execute(
        f"SELECT * FROM {table} WHERE paper_id = ? AND topic = ?",
        (reference.record_key, reference.topic),
    ).fetchone()


def _paper_history(rows: list[tuple]) -> list[dict]:
    papers = []
    seen = set()
    for row in rows:
        paper_id = row[0]
        if paper_id in seen:
            continue
        seen.add(paper_id)
        papers.append(
            {
                "paper_id": paper_id,
                "title": row[2],
                "doi": row[3],
                "arxiv_id": row[4],
                "authors": json.loads(row[5]),
                "year": row[6],
                "evidence_level": row[7],
            }
        )
    return papers


def _topic_distance(references: list[MemoryReference], topic: str) -> float | None:
    distances = [
        reference.distance
        for reference in references
        if reference.topic == topic and reference.distance is not None
    ]
    return min(distances) if distances else None
