import json
import sqlite3
from pathlib import Path

from app.evaluation.schemas import EvaluationResult


DEFAULT_EVALUATION_DB = Path("data/evaluation/evaluation.db")


class EvaluationRepository:
    def __init__(self, db_path: str | Path = DEFAULT_EVALUATION_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS evaluation_runs (
                    evaluation_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    research_topic TEXT,
                    evaluation_version TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    overall_score REAL NOT NULL,
                    result_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_evaluation_run_id "
                "ON evaluation_runs(run_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_evaluation_topic_version "
                "ON evaluation_runs(research_topic, evaluation_version)"
            )

    def save(self, result: EvaluationResult) -> str:
        payload = result.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO evaluation_runs (
                    evaluation_id, run_id, research_topic, evaluation_version,
                    created_at, status, overall_score, result_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(evaluation_id) DO UPDATE SET
                    status = excluded.status,
                    overall_score = excluded.overall_score,
                    result_json = excluded.result_json
                """,
                (
                    result.evaluation_id,
                    result.run_id,
                    result.research_topic,
                    result.evaluation_version,
                    result.created_at,
                    result.status,
                    result.overall_score,
                    payload,
                ),
            )
        return result.evaluation_id

    def load(self, evaluation_id: str) -> EvaluationResult:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT result_json FROM evaluation_runs WHERE evaluation_id = ?",
                (evaluation_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"未找到评估记录：{evaluation_id}")
        return EvaluationResult.model_validate_json(row["result_json"])

    def latest_for_run(self, run_id: str) -> EvaluationResult | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT result_json FROM evaluation_runs
                WHERE run_id = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (run_id,),
            ).fetchone()
        return (
            EvaluationResult.model_validate_json(row["result_json"])
            if row
            else None
        )

    def list_results(
        self,
        evaluation_version: str | None = None,
        limit: int = 100,
    ) -> list[EvaluationResult]:
        sql = "SELECT result_json FROM evaluation_runs"
        params: list[object] = []
        if evaluation_version:
            sql += " WHERE evaluation_version = ?"
            params.append(evaluation_version)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            EvaluationResult.model_validate_json(row["result_json"])
            for row in rows
        ]

    def export_json(self, evaluation_id: str, output_path: str | Path) -> Path:
        result = self.load(evaluation_id)
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(result.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path
