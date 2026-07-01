from pathlib import Path

from app.checkpoint import manager as checkpoint_module
from app.checkpoint.manager import CheckpointManager


def test_restore_and_fork_from_checkpoint(tmp_path: Path, monkeypatch):
    local_manager = CheckpointManager(tmp_path / "checkpoints.db")
    monkeypatch.setattr(checkpoint_module, "_DEFAULT_MANAGER", local_manager)
    checkpoint_id = checkpoint_module.save_checkpoint(
        {
            "run_id": "original-run",
            "research_topic": "RAG evaluation",
            "search_queries": ["RAG evaluation"],
            "current_step": "query_planning",
            "next_node": "tool_router",
        },
        "query_planner_agent",
    )

    restored = checkpoint_module.restore_from_checkpoint(checkpoint_id)
    forked = checkpoint_module.fork_from_checkpoint(
        checkpoint_id,
        {"research_topic": "multimodal RAG evaluation"},
    )
    original = checkpoint_module.load_checkpoint(checkpoint_id)

    assert restored["restored_from_checkpoint"] == checkpoint_id
    assert forked["research_topic"] == "multimodal RAG evaluation"
    assert forked["forked_from_checkpoint"] == checkpoint_id
    assert forked["checkpoint_id"] != checkpoint_id
    assert forked["run_id"] != restored["run_id"]
    assert forked["checkpoint_ids"] == [forked["checkpoint_id"]]
    assert original["research_topic"] == "RAG evaluation"
    assert len(local_manager.list_checkpoints(run_id="original-run", limit=None)) == 1
    assert len(local_manager.list_checkpoints(run_id=forked["run_id"], limit=None)) == 1
