import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any


DEFAULT_CACHE_DB = Path("data/cache/cache.db")


class SQLiteCache:
    def __init__(self, db_path: str | Path = DEFAULT_CACHE_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.execute("PRAGMA journal_mode=WAL")
        return connection

    def _ensure_schema(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS cache_entries (
                    cache_key TEXT PRIMARY KEY,
                    cache_type TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_entries_type ON cache_entries(cache_type)"
            )

    def get(self, cache_key: str) -> Any | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT value_json FROM cache_entries WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        try:
            return json.loads(row[0])
        except (TypeError, json.JSONDecodeError):
            return None

    def set(self, cache_key: str, cache_type: str, value: Any) -> None:
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        value_json = json.dumps(value, ensure_ascii=False, default=str)
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO cache_entries
                (cache_key, cache_type, value_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    cache_type = excluded.cache_type,
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (cache_key, cache_type, value_json, now, now),
            )

    def exists(self, cache_key: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM cache_entries WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        return row is not None


def get_cache(cache_key: str) -> Any | None:
    return SQLiteCache().get(cache_key)


def set_cache(cache_key: str, cache_type: str, value: Any) -> None:
    SQLiteCache().set(cache_key, cache_type, value)


def cache_exists(cache_key: str) -> bool:
    return SQLiteCache().exists(cache_key)
