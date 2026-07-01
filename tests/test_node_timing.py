from pathlib import Path

from app.checkpoint.manager import CheckpointManager
from app.graph import workflow as workflow_module
from app.observability import node_timing
from app.observability.node_timing import (
    execute_node_with_timing,
    format_duration,
    summarize_node_timings,
)
from app.storage.sqlite_store import SQLiteStateStore


def test_execute_node_records_duration_and_logs(monkeypatch, caplog):
    clock = iter([10.0, 10.25])
    timestamps = iter(
        [
            "2026-06-29T10:00:00.000+08:00",
            "2026-06-29T10:00:00.250+08:00",
        ]
    )
    monkeypatch.setattr(node_timing, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(node_timing, "_now_iso", lambda: next(timestamps))

    with caplog.at_level("INFO"):
        state = execute_node_with_timing(
            "demo_node",
            lambda current: {
                "current_step": "demo_finished",
                "active_agent": "demo_agent",
                "next_node": "end",
            },
            {"run_id": "run-timing-test"},
        )

    timing = state["node_timings"][0]
    assert timing["node"] == "demo_node"
    assert timing["duration_ms"] == 250.0
    assert timing["started_at"].startswith("2026-06-29T10:00:00")
    assert timing["current_step"] == "demo_finished"
    assert "duration_ms=250.00" in caplog.text


def test_summary_aggregates_repeated_node_calls():
    summary = summarize_node_timings(
        [
            {"node": "writer_agent", "duration_ms": 1200},
            {"node": "writer_agent", "duration_ms": 800},
            {"node": "critic_agent", "duration_ms": 500},
        ]
    )

    assert summary["execution_count"] == 3
    assert summary["total_ms"] == 2500
    assert summary["slowest"]["node"] == "writer_agent"
    assert summary["by_node"][0] == {
        "node": "writer_agent",
        "calls": 2,
        "total_ms": 2000.0,
        "average_ms": 1000.0,
        "max_ms": 1200.0,
    }
    assert format_duration(summary["total_ms"]) == "2.50 s"


def test_continue_workflow_appends_timing_and_persists_it(
    tmp_path: Path,
    monkeypatch,
):
    checkpoint_manager = CheckpointManager(tmp_path / "checkpoints.db")
    state_store = SQLiteStateStore(tmp_path / "state.db")
    monkeypatch.setattr(workflow_module, "CHECKPOINT_MANAGER", checkpoint_manager)
    monkeypatch.setattr(workflow_module, "SQLiteStateStore", lambda: state_store)
    monkeypatch.setitem(
        workflow_module.NODE_FUNCTIONS,
        "timed_test_node",
        lambda state: {
            "current_step": "timed_test_finished",
            "active_agent": "timed_test_agent",
            "next_node": "end",
        },
    )
    monkeypatch.setitem(
        workflow_module.ROUTE_FUNCTIONS,
        "timed_test_node",
        lambda state: "end",
    )

    state = workflow_module.continue_workflow_from_state(
        {"run_id": "run-continue-timing"},
        start_node="timed_test_node",
        max_steps=1,
    )

    assert state["node_timings"][-1]["node"] == "timed_test_node"
    assert state_store.load_run("run-continue-timing")["node_timings"][-1]["node"] == "timed_test_node"
    checkpoint = checkpoint_manager.load_checkpoint(state["latest_checkpoint_id"])
    assert checkpoint["node_timings"][-1]["current_step"] == "timed_test_finished"
