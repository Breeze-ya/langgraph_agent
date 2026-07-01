import json
import sqlite3
from pathlib import Path

from app.checkpoint.manager import CheckpointManager
from app.evaluation.repository import EvaluationRepository
from app.graph import nodes as nodes_module
from app.graph import workflow as workflow_module
from app.graph.nodes import human_review_node, memory_read_node, memory_write_node
from app.hitl import review as review_module
from app.memory.long_term import (
    build_memory_candidates,
    save_memory_candidates,
    save_read_paper,
    save_user_preference,
    search_memory_by_topic,
)
from app.memory.long_term_repository import LongTermMemoryStore
from app.memory.schemas import MemorySearchResult
from app.storage.sqlite_store import SQLiteStateStore


def _completed_state() -> dict:
    paper = {
        "paper_id": "paper-001",
        "title": "RAG Evaluation Benchmark",
        "authors": ["Alice"],
        "year": 2025,
        "doi": "10.1000/rag.001",
        "evidence_level": "full_text",
        "local_pdf_path": r"C:\private\paper.pdf",
    }
    return {
        "research_topic": "RAG evaluation",
        "user_keywords": ["RAG", "evaluation"],
        "year_range": {"start": 2020, "end": 2026},
        "citation_style": "gbt7714",
        "selected_papers": [paper],
        "reading_notes": [{"paper_id": "paper-001"}],
        "draft_outline": "1. 研究背景\n2. 方法比较\n3. 发展趋势",
        "final_report": "# RAG evaluation survey",
    }


def test_memory_candidates_are_not_written_before_human_approval(
    tmp_path: Path,
    monkeypatch,
):
    db_path = tmp_path / "memory.db"
    state = _completed_state()
    paused = memory_write_node(state)

    assert paused["review_type"] == "long_term_memory"
    assert paused["requires_user_action"] is True
    assert any(
        item["memory_type"] == "survey_report" for item in paused["review_items"]
    )
    assert not db_path.exists()

    monkeypatch.setattr(
        review_module,
        "save_memory_candidates",
        lambda items: save_memory_candidates(items, db_path, use_vector=False),
    )
    approved = human_review_node(
        {**state, **paused, "human_action": "approve", "human_feedback": "确认保存"}
    )

    assert approved["review_status"] == "memory_saved"
    assert approved["memory_saved_count"] == len(paused["review_items"])
    assert "RAG Evaluation Benchmark" in search_memory_by_topic(
        "RAG evaluation", db_path, use_vector=False
    )
    search_result = nodes_module.search_long_term_memory(
        "RAG evaluation", db_path=db_path, use_vector=False
    )
    assert search_result.matched_research[0]["report"] == "# RAG evaluation survey"
    assert search_result.matched_research[0]["papers"][0]["paper_id"] == "paper-001"


def test_reject_does_not_write_long_term_memory(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "memory.db"
    paused = memory_write_node(_completed_state())
    called = False

    def fail_if_called(items):
        nonlocal called
        called = True
        return 0

    monkeypatch.setattr(review_module, "save_memory_candidates", fail_if_called)
    rejected = human_review_node(
        {**_completed_state(), **paused, "human_action": "reject"}
    )

    assert rejected["review_status"] == "memory_rejected"
    assert rejected["memory_saved_count"] == 0
    assert called is False
    assert not db_path.exists()


def test_can_save_read_paper_and_search_by_topic(tmp_path: Path):
    db_path = tmp_path / "memory.db"
    save_user_preference(
        {
            "topic": "RAG evaluation",
            "keywords": ["benchmark", "faithfulness"],
            "year_start": 2020,
            "year_end": 2026,
            "citation_style": "gbt7714",
        },
        db_path,
    )
    save_read_paper(
        {
            "paper_id": "paper-read-001",
            "topic": "RAG evaluation",
            "title": "Evaluation of Retrieval-Augmented Generation",
            "year": 2024,
            "authors": ["Bob"],
            "evidence_level": "full_text",
            "local_pdf_path": r"D:\private\read.pdf",
        },
        db_path,
    )

    context = search_memory_by_topic("RAG", db_path, use_vector=False)

    assert "benchmark" in context
    assert "Evaluation of Retrieval-Augmented Generation" in context
    assert "private" not in context


def test_new_task_reads_memory_context(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "memory.db"
    save_user_preference(
        {
            "topic": "multimodal RAG",
            "keywords": ["table retrieval", "vision-language model"],
            "citation_style": "apa",
        },
        db_path,
    )
    monkeypatch.setattr(
        nodes_module,
        "search_long_term_memory",
        lambda topic: MemorySearchResult(
            context=search_memory_by_topic(topic, db_path, use_vector=False)
        ),
    )

    state = memory_read_node({"research_topic": "multimodal RAG"})

    assert "table retrieval" in state["memory_context"]
    assert state["active_agent"] == "memory_read_node"
    assert state["next_node"] == "supervisor_agent"


def test_new_task_pauses_before_search_when_prior_research_matches(monkeypatch):
    matched_research = [
        {
            "topic": "RAG evaluation",
            "papers": [
                {
                    "paper_id": "paper-001",
                    "title": "RAG Evaluation Benchmark",
                    "authors": ["Alice"],
                    "year": 2025,
                    "evidence_level": "full_text",
                }
            ],
            "report": "# Previous RAG Survey",
            "outline": "1. Background",
            "distance": 0.1,
        }
    ]
    monkeypatch.setattr(
        nodes_module,
        "search_long_term_memory",
        lambda topic: MemorySearchResult(
            context="previous context",
            matched_count=3,
            semantic_match_count=1,
            matched_research=matched_research,
        ),
    )

    paused = memory_read_node({"research_topic": "RAG evaluation methods"})

    assert paused["review_type"] == "memory_reuse"
    assert paused["review_items"] == matched_research
    assert paused["requires_user_action"] is True
    assert paused["next_node"] == "human_review"

    approved = human_review_node({**paused, "human_action": "approve"})
    assert approved["memory_reuse_confirmed"] is True
    assert approved["next_node"] == "supervisor_agent"
    assert approved["memory_context"] == "previous context"

    ignored = human_review_node({**paused, "human_action": "reject"})
    assert ignored["memory_reuse_confirmed"] is False
    assert ignored["next_node"] == "supervisor_agent"
    assert ignored["memory_context"] == ""


def test_approved_legacy_report_is_backfilled_from_runtime_db(tmp_path: Path):
    memory_db = tmp_path / "memory.db"
    runtime_db = tmp_path / "runtime.db"
    store = LongTermMemoryStore(memory_db)
    store.save_user_preference(
        {
            "topic": "fault diagnosis",
            "keywords": ["fault diagnosis"],
            "citation_style": "gbt7714",
        }
    )
    with sqlite3.connect(runtime_db) as conn:
        conn.execute(
            """
            CREATE TABLE workflow_runs (
                run_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                research_topic TEXT,
                final_step TEXT,
                state_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO workflow_runs VALUES (?, ?, ?, ?, ?)",
            (
                "run-1",
                "2026-06-29T16:41:42",
                "fault diagnosis",
                "memory_saved",
                json.dumps({"final_report": "# Historical fault diagnosis survey"}),
            ),
        )

    assert store.backfill_reports_from_runtime(runtime_db) == 1
    result = nodes_module.search_long_term_memory(
        "fault diagnosis", db_path=memory_db, use_vector=False
    )
    assert result.matched_research[0]["report"] == "# Historical fault diagnosis survey"


def test_private_paths_are_removed_from_saved_memory(tmp_path: Path):
    db_path = tmp_path / "memory.db"
    candidates = build_memory_candidates(
        {
            **_completed_state(),
            "draft_outline": r"1. 参考 C:\Users\alice\private\outline.md\n2. 方法比较",
        }
    )

    save_memory_candidates(candidates, db_path, use_vector=False)
    context = search_memory_by_topic("RAG evaluation", db_path, use_vector=False)

    assert "C:\\Users\\alice" not in context
    assert "[PATH_REMOVED]" in context


def test_final_report_enters_memory_review_in_main_workflow(
    tmp_path: Path,
    monkeypatch,
):
    checkpoint_manager = CheckpointManager(tmp_path / "checkpoints.db")
    state_store = SQLiteStateStore(tmp_path / "state.db")
    monkeypatch.setattr(workflow_module, "CHECKPOINT_MANAGER", checkpoint_manager)
    monkeypatch.setattr(workflow_module, "SQLiteStateStore", lambda: state_store)
    monkeypatch.setattr(
        nodes_module,
        "EvaluationRepository",
        lambda: EvaluationRepository(tmp_path / "evaluation.db"),
    )
    monkeypatch.setenv("EVALUATION_LLM_JUDGE_ENABLED", "false")

    result = workflow_module.continue_workflow_from_state(
        {**_completed_state(), "run_id": "memory-flow-run"},
        start_node="final_report",
    )

    assert result["review_type"] == "long_term_memory"
    assert result["requires_user_action"] is True
    assert result["active_agent"] == "memory_write_node"
    assert result["next_node"] == "end"
    assert result["evaluation_result"]
