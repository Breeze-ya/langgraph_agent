import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4


DEFAULT_CHECKPOINT_DB = Path("data/checkpoints/checkpoints.db")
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
                    parent_checkpoint_id TEXT
                )
                """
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
        state_json = json.dumps(safe_state, ensure_ascii=False, default=_json_default)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO checkpoints
                (checkpoint_id, node, created_at, state_json, parent_checkpoint_id)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    checkpoint_id,
                    node_name,
                    created_at,
                    state_json,
                    parent_checkpoint_id,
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
        return json.loads(row[0])

    def list_checkpoints(self, limit: int = 50) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT checkpoint_id, node, created_at, state_json, parent_checkpoint_id
                FROM checkpoints
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        checkpoints = []
        for checkpoint_id, node, created_at, state_json, parent_id in rows:
            state = json.loads(state_json)
            checkpoints.append(
                {
                    "checkpoint_id": checkpoint_id,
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


def list_checkpoints() -> list[dict]:
    return _DEFAULT_MANAGER.list_checkpoints()


def restore_from_checkpoint(checkpoint_id: str) -> dict:
    state = load_checkpoint(checkpoint_id)
    return {**state, "restored_from_checkpoint": checkpoint_id}


def fork_from_checkpoint(checkpoint_id: str, state_updates: dict) -> dict:
    state = restore_from_checkpoint(checkpoint_id)
    forked_state = {
        **state,
        **state_updates,
        "forked_from_checkpoint": checkpoint_id,
    }
    new_checkpoint_id = _DEFAULT_MANAGER.save_checkpoint(
        forked_state,
        node_name=forked_state.get("current_step", "forked"),
        parent_checkpoint_id=checkpoint_id,
    )
    return {**forked_state, "checkpoint_id": new_checkpoint_id}
