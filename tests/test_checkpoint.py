import json
import sqlite3
from pathlib import Path

from app.checkpoint.manager import LEGACY_RUN_ID, CheckpointManager
from app.graph import workflow as workflow_module
from app.storage.sqlite_store import SQLiteStateStore


def test_checkpoint_save_list_and_load(tmp_path: Path):
    manager = CheckpointManager(tmp_path / "checkpoints.db")
    checkpoint_id = manager.save_checkpoint(
        {
            "run_id": "run-checkpoint-test",
            "research_topic": "RAG evaluation",
            "selected_papers": [{"paper_id": "paper_001"}],
            "evidence_levels": {"paper_001": "full_text"},
            "non_serializable": object(),
        },
        "evidence_grading",
    )

    checkpoints = manager.list_checkpoints()
    restored = manager.load_checkpoint(checkpoint_id)

    assert checkpoints[0]["checkpoint_id"] == checkpoint_id
    assert checkpoints[0]["run_id"] == "run-checkpoint-test"
    assert restored["research_topic"] == "RAG evaluation"
    assert restored["selected_papers"][0]["paper_id"] == "paper_001"
    assert restored["evidence_levels"]["paper_001"] == "full_text"
    assert isinstance(restored["non_serializable"], str)


def test_list_checkpoints_returns_all_items_for_one_run(tmp_path: Path):
    manager = CheckpointManager(tmp_path / "checkpoints.db")
    for index in range(12):
        manager.save_checkpoint(
            {
                "run_id": "run-a",
                "research_topic": "RAG evaluation",
                "current_step": f"step-{index}",
            },
            f"node-{index}",
        )
    manager.save_checkpoint(
        {"run_id": "run-b", "current_step": "other-run"},
        "other-node",
    )

    checkpoints = manager.list_checkpoints(run_id="run-a", limit=None)

    assert len(checkpoints) == 12
    assert all(item["run_id"] == "run-a" for item in checkpoints)
    assert [item["node"] for item in checkpoints] == [
        f"node-{index}" for index in range(12)
    ]


def test_workflow_checkpoints_share_the_run_id(tmp_path: Path, monkeypatch):
    checkpoint_manager = CheckpointManager(tmp_path / "checkpoints.db")
    state_store = SQLiteStateStore(tmp_path / "state.db")
    monkeypatch.setattr(workflow_module, "CHECKPOINT_MANAGER", checkpoint_manager)
    monkeypatch.setattr(workflow_module, "SQLiteStateStore", lambda: state_store)
    monkeypatch.setenv("APP_DISABLE_DOTENV", "1")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    state = workflow_module.run_workflow("RAG evaluation")
    checkpoints = checkpoint_manager.list_checkpoints(
        run_id=state["run_id"],
        limit=None,
    )

    assert checkpoints
    assert all(item["run_id"] == state["run_id"] for item in checkpoints)
    assert state_store.load_run(state["run_id"])["run_id"] == state["run_id"]


def test_existing_checkpoint_database_is_migrated_to_run_groups(tmp_path: Path):
    db_path = tmp_path / "legacy-checkpoints.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE checkpoints (
                checkpoint_id TEXT PRIMARY KEY,
                node TEXT NOT NULL,
                created_at TEXT NOT NULL,
                state_json TEXT NOT NULL,
                parent_checkpoint_id TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO checkpoints VALUES (?, ?, ?, ?, ?)",
            (
                "ckpt_with_run",
                "input",
                "2026-06-28T12:00:00",
                json.dumps({"run_id": "old-run", "current_step": "input"}),
                None,
            ),
        )
        conn.execute(
            "INSERT INTO checkpoints VALUES (?, ?, ?, ?, ?)",
            (
                "ckpt_without_run",
                "input",
                "2026-06-28T12:00:01",
                json.dumps({"current_step": "input"}),
                None,
            ),
        )

    manager = CheckpointManager(db_path)

    assert len(manager.list_checkpoints(run_id="old-run", limit=None)) == 1
    assert len(manager.list_checkpoints(run_id=LEGACY_RUN_ID, limit=None)) == 1
