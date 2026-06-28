from pathlib import Path

from app.checkpoint.manager import CheckpointManager


def test_checkpoint_save_list_and_load(tmp_path: Path):
    manager = CheckpointManager(tmp_path / "checkpoints.db")
    checkpoint_id = manager.save_checkpoint(
        {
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
    assert restored["research_topic"] == "RAG evaluation"
    assert restored["selected_papers"][0]["paper_id"] == "paper_001"
    assert restored["evidence_levels"]["paper_001"] == "full_text"
    assert isinstance(restored["non_serializable"], str)
