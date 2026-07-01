import json
import sqlite3
from datetime import datetime
from pathlib import Path

from app.memory.privacy import sanitize_memory_value
from app.memory.schemas import (
    PaperMemory,
    SurveyReportMemory,
    SurveyTemplateMemory,
    UserPreferenceMemory,
)


DEFAULT_MEMORY_DB = Path("data/memory/memory.db")
DEFAULT_RUNTIME_DB = Path("data/runtime/app_state.db")


class LongTermMemoryStore:
    def __init__(self, db_path: str | Path = DEFAULT_MEMORY_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS user_preferences (
                    topic TEXT PRIMARY KEY,
                    keywords_json TEXT NOT NULL,
                    year_start INTEGER,
                    year_end INTEGER,
                    citation_style TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS read_papers (
                    paper_id TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    title TEXT NOT NULL,
                    doi TEXT,
                    arxiv_id TEXT,
                    authors_json TEXT NOT NULL,
                    year INTEGER,
                    evidence_level TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (paper_id, topic)
                );
                CREATE TABLE IF NOT EXISTS core_papers (
                    paper_id TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    title TEXT NOT NULL,
                    doi TEXT,
                    arxiv_id TEXT,
                    authors_json TEXT NOT NULL,
                    year INTEGER,
                    evidence_level TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (paper_id, topic)
                );
                CREATE TABLE IF NOT EXISTS survey_templates (
                    topic TEXT PRIMARY KEY,
                    structure TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS survey_reports (
                    topic TEXT PRIMARY KEY,
                    report TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
        if (
            self.db_path.resolve() == DEFAULT_MEMORY_DB.resolve()
            and DEFAULT_RUNTIME_DB.exists()
        ):
            self.backfill_reports_from_runtime(DEFAULT_RUNTIME_DB)

    def save_user_preference(self, preference: UserPreferenceMemory | dict) -> None:
        item = _validated_preference(preference)
        now = _now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_preferences
                (topic, keywords_json, year_start, year_end, citation_style, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(topic) DO UPDATE SET
                    keywords_json = excluded.keywords_json,
                    year_start = excluded.year_start,
                    year_end = excluded.year_end,
                    citation_style = excluded.citation_style,
                    updated_at = excluded.updated_at
                """,
                (
                    item.topic,
                    json.dumps(item.keywords, ensure_ascii=False),
                    item.year_start,
                    item.year_end,
                    item.citation_style,
                    now,
                    now,
                ),
            )

    def save_read_paper(self, paper: PaperMemory | dict) -> None:
        self._save_paper("read_papers", paper)

    def save_core_paper(self, paper: PaperMemory | dict) -> None:
        self._save_paper("core_papers", paper)

    def _save_paper(self, table: str, paper: PaperMemory | dict) -> None:
        if table not in {"read_papers", "core_papers"}:
            raise ValueError(f"不支持的论文记忆表：{table}")
        item = _validated_paper(paper)
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO {table}
                (paper_id, topic, title, doi, arxiv_id, authors_json,
                 year, evidence_level, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(paper_id, topic) DO UPDATE SET
                    title = excluded.title,
                    doi = excluded.doi,
                    arxiv_id = excluded.arxiv_id,
                    authors_json = excluded.authors_json,
                    year = excluded.year,
                    evidence_level = excluded.evidence_level
                """,
                (
                    item.paper_id,
                    item.topic,
                    item.title,
                    item.doi,
                    item.arxiv_id,
                    json.dumps(item.authors, ensure_ascii=False),
                    item.year,
                    item.evidence_level,
                    _now(),
                ),
            )

    def save_survey_template(self, template: SurveyTemplateMemory | dict) -> None:
        item = _validated_template(template)
        now = _now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO survey_templates
                (topic, structure, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(topic) DO UPDATE SET
                    structure = excluded.structure,
                    updated_at = excluded.updated_at
                """,
                (item.topic, item.structure, now, now),
            )

    def save_survey_report(self, report: SurveyReportMemory | dict) -> None:
        item = _validated_report(report)
        now = _now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO survey_reports
                (topic, report, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(topic) DO UPDATE SET
                    report = excluded.report,
                    updated_at = excluded.updated_at
                """,
                (item.topic, item.report, now, now),
            )

    def backfill_reports_from_runtime(self, runtime_db_path: str | Path) -> int:
        runtime_path = Path(runtime_db_path)
        if not runtime_path.exists():
            return 0

        with self._connect() as memory_conn:
            approved_topics = {
                row[0]
                for row in memory_conn.execute(
                    "SELECT topic FROM user_preferences"
                ).fetchall()
            }
            existing_topics = {
                row[0]
                for row in memory_conn.execute(
                    "SELECT topic FROM survey_reports"
                ).fetchall()
            }

        migrated = 0
        with sqlite3.connect(runtime_path) as runtime_conn:
            rows = runtime_conn.execute(
                """
                SELECT research_topic, state_json
                FROM workflow_runs
                WHERE final_step = 'memory_saved'
                ORDER BY created_at DESC
                """
            ).fetchall()
        for topic, state_json in rows:
            if not topic or topic not in approved_topics or topic in existing_topics:
                continue
            try:
                state = json.loads(state_json)
            except json.JSONDecodeError:
                continue
            report = sanitize_memory_value(state.get("final_report", ""))
            if not report:
                continue
            self.save_survey_report({"topic": topic, "report": report})
            existing_topics.add(topic)
            migrated += 1
        return migrated

def _validated_preference(value: UserPreferenceMemory | dict) -> UserPreferenceMemory:
    payload = value.model_dump() if isinstance(value, UserPreferenceMemory) else value
    return UserPreferenceMemory.model_validate(sanitize_memory_value(payload))


def _validated_paper(value: PaperMemory | dict) -> PaperMemory:
    payload = value.model_dump() if isinstance(value, PaperMemory) else value
    return PaperMemory.model_validate(sanitize_memory_value(payload))


def _validated_template(value: SurveyTemplateMemory | dict) -> SurveyTemplateMemory:
    payload = value.model_dump() if isinstance(value, SurveyTemplateMemory) else value
    return SurveyTemplateMemory.model_validate(sanitize_memory_value(payload))


def _validated_report(value: SurveyReportMemory | dict) -> SurveyReportMemory:
    payload = value.model_dump() if isinstance(value, SurveyReportMemory) else value
    return SurveyReportMemory.model_validate(sanitize_memory_value(payload))


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")
