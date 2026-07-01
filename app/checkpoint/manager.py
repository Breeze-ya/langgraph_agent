import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4


DEFAULT_CHECKPOINT_DB = Path("data/checkpoints/checkpoints.db")
LEGACY_RUN_ID = "legacy-unscoped"
SENSITIVE_KEYS = {
    "LLM_API_KEY",
    "OPENALEX_API_KEY",
    "UNPAYWALL_EMAIL",
    "api_key",
    "access_token",
}


def _json_default(value: Any) -> str:
    return str(value)


def _sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: "[FILTERED]" if key in SENSITIVE_KEYS else _sanitize(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except TypeError:
        return str(value)


class CheckpointManager:
    def __init__(self, db_path: str | Path = DEFAULT_CHECKPOINT_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    checkpoint_id TEXT PRIMARY KEY,
                    node TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    run_id TEXT
                )
                """
            )
            columns = {
                row[1]
                for row in conn.execute("PRAGMA table_info(checkpoints)").fetchall()
            }
            if "run_id" not in columns:
                conn.execute("ALTER TABLE checkpoints ADD COLUMN run_id TEXT")
            self._backfill_run_ids(conn)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_checkpoints_run_id ON checkpoints(run_id)"
            )

    @staticmethod
    def _backfill_run_ids(conn: sqlite3.Connection) -> None:
        rows = conn.execute(
            "SELECT checkpoint_id, state_json FROM checkpoints WHERE run_id IS NULL"
        ).fetchall()
        for checkpoint_id, state_json in rows:
            try:
                run_id = json.loads(state_json).get("run_id")
            except (TypeError, ValueError):
                run_id = None
            conn.execute(
                "UPDATE checkpoints SET run_id = ? WHERE checkpoint_id = ?",
                (run_id or LEGACY_RUN_ID, checkpoint_id),
            )

    def save_checkpoint(
        self,
        state: dict,
        node_name: str,
        parent_checkpoint_id: str | None = None,
    ) -> str:
        checkpoint_id = f"ckpt_{uuid4().hex[:12]}"
        created_at = datetime.now().isoformat(timespec="seconds")
        safe_state = _sanitize(state)
        run_id = safe_state.get("run_id") or LEGACY_RUN_ID
        safe_state["run_id"] = run_id
        state_json = json.dumps(safe_state, ensure_ascii=False, default=_json_default)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO checkpoints
                (checkpoint_id, node, created_at, state_json, parent_checkpoint_id, run_id)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    checkpoint_id,
                    node_name,
                    created_at,
                    state_json,
                    parent_checkpoint_id,
                    run_id,
                ),
            )
        return checkpoint_id

    def load_checkpoint(self, checkpoint_id: str) -> dict:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT state_json FROM checkpoints WHERE checkpoint_id = ?",
                (checkpoint_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"未找到 checkpoint：{checkpoint_id}")
        state = json.loads(row[0])
        checkpoint_ids = list(state.get("checkpoint_ids", []))
        if checkpoint_id not in checkpoint_ids:
            checkpoint_ids.append(checkpoint_id)
        return {
            **state,
            "latest_checkpoint_id": checkpoint_id,
            "checkpoint_ids": checkpoint_ids,
        }

    def list_checkpoints(
        self,
        run_id: str | None = None,
        limit: int | None = 50,
    ) -> list[dict]:
        where_clause = "WHERE run_id = ?" if run_id else ""
        order_direction = "ASC" if run_id else "DESC"
        parameters: list[Any] = [run_id] if run_id else []
        limit_clause = ""
        if limit is not None:
            limit_clause = "LIMIT ?"
            parameters.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT checkpoint_id, node, created_at, state_json,
                       parent_checkpoint_id, run_id
                FROM checkpoints
                {where_clause}
                ORDER BY created_at {order_direction}, rowid {order_direction}
                {limit_clause}
                """,
                parameters,
            ).fetchall()
        checkpoints = []
        for checkpoint_id, node, created_at, state_json, parent_id, item_run_id in rows:
            state = json.loads(state_json)
            checkpoints.append(
                {
                    "checkpoint_id": checkpoint_id,
                    "run_id": item_run_id,
                    "node": node,
                    "created_at": created_at,
                    "parent_checkpoint_id": parent_id,
                    "summary": {
                        "research_topic": state.get("research_topic"),
                        "current_step": state.get("current_step"),
                        "active_agent": state.get("active_agent"),
                        "next_node": state.get("next_node"),
                    },
                }
            )
        return checkpoints


_DEFAULT_MANAGER = CheckpointManager()


def save_checkpoint(state: dict, node_name: str) -> str:
    return _DEFAULT_MANAGER.save_checkpoint(state, node_name)


def load_checkpoint(checkpoint_id: str) -> dict:
    return _DEFAULT_MANAGER.load_checkpoint(checkpoint_id)


def list_checkpoints(
    run_id: str | None = None,
    limit: int | None = 50,
) -> list[dict]:
    return _DEFAULT_MANAGER.list_checkpoints(run_id=run_id, limit=limit)


def restore_from_checkpoint(checkpoint_id: str) -> dict:
    state = load_checkpoint(checkpoint_id)
    return {**state, "restored_from_checkpoint": checkpoint_id}


def fork_from_checkpoint(checkpoint_id: str, state_updates: dict) -> dict:
    state = restore_from_checkpoint(checkpoint_id)
    run_id = str(uuid4())
    forked_state = {
        **state,
        **state_updates,
        "run_id": run_id,
        "forked_from_checkpoint": checkpoint_id,
        "restored_from_checkpoint": "",
        "checkpoint_ids": [],
    }
    new_checkpoint_id = _DEFAULT_MANAGER.save_checkpoint(
        forked_state,
        node_name=forked_state.get("current_step", "forked"),
        parent_checkpoint_id=checkpoint_id,
    )
    return {
        **forked_state,
        "checkpoint_id": new_checkpoint_id,
        "latest_checkpoint_id": new_checkpoint_id,
        "checkpoint_ids": [new_checkpoint_id],
    }
