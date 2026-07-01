import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4


DEFAULT_DB_PATH = Path("data/runtime/app_state.db")


def _json_default(value: Any) -> str:
    return str(value)


class SQLiteStateStore:
    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workflow_runs (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    research_topic TEXT,
                    final_step TEXT,
                    state_json TEXT NOT NULL
                )
                """
            )

    def save_run(self, state: dict) -> str:
        run_id = state.get("run_id") or str(uuid4())
        created_at = datetime.now().isoformat(timespec="seconds")
        stored_state = {**state, "run_id": run_id}
        state_json = json.dumps(stored_state, ensure_ascii=False, default=_json_default)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO workflow_runs
                (run_id, created_at, research_topic, final_step, state_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    research_topic = excluded.research_topic,
                    final_step = excluded.final_step,
                    state_json = excluded.state_json
                """,
                (
                    run_id,
                    created_at,
                    stored_state.get("research_topic"),
                    stored_state.get("current_step"),
                    state_json,
                ),
            )
        return run_id

    def load_run(self, run_id: str) -> dict:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT state_json FROM workflow_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"未找到 workflow run：{run_id}")
        return json.loads(row[0])

    def list_runs(self, limit: int = 20) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, created_at, research_topic, final_step
                FROM workflow_runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "run_id": row[0],
                "created_at": row[1],
                "research_topic": row[2],
                "final_step": row[3],
            }
            for row in rows
        ]
