from copy import deepcopy

from app.memory.context_compressor import (
    PAPER_TEXT_LIMIT,
    PROTECTED_STATE_FIELDS,
    compress_before_writer,
    compress_long_paper_texts,
)
from app.graph import nodes


def test_long_paper_is_compressed_after_reading_without_losing_core_fields():
    long_text = (
        "Introduction research problem and background. "
        "Method uses a diagnostic neural network. "
        "Experiment uses Dataset A and F1 metric. "
        "Conclusion reports improvements and limitations. "
    ) * 180
    assert len(long_text) > PAPER_TEXT_LIMIT
    reading_notes = [
        {
            "paper_id": "paper-long",
            "research_problem": "fault diagnosis",
            "method": "neural network",
            "dataset": "Dataset A",
            "metrics": "F1",
            "main_findings": "improved diagnosis",
            "limitations": "single dataset",
        }
    ]
    state = {
        "research_topic": "fault diagnosis",
        "selected_papers": [
            {
                "paper_id": "paper-long",
                "title": "Long Paper",
                "authors": ["Alice"],
                "year": 2025,
                "doi": "10.1000/long",
                "evidence_level": "full_text",
            }
        ],
        "evidence_levels": {"paper-long": "full_text"},
        "reading_notes": reading_notes,
        "paper_notes": {"paper-long": reading_notes[0]},
        "parsed_papers": {"paper-long": long_text},
        "parsed_paper_pages": [{"paper_id": "unused"}],
    }
    state["parsed_paper_pages"] = {
        "paper-long": [{"page": 1, "text": long_text}]
    }

    patch = compress_long_paper_texts(state)
    paper = patch["selected_papers"][0]

    assert len(patch["parsed_papers"]["paper-long"]) <= 4000
    assert paper["text_summary"]["paper_id"] == "paper-long"
    assert paper["key_passages"]
    assert paper["paper_id"] == "paper-long"
    assert paper["title"] == "Long Paper"
    assert paper["evidence_level"] == "full_text"
    assert state["reading_notes"] == reading_notes
    assert patch["context_compression_log"][-1]["stage"] == "after_reading"
    assert patch["context_compression_log"][-1]["estimated_tokens_before"] > patch[
        "context_compression_log"
    ][-1]["estimated_tokens_after"]


def test_writer_compression_keeps_recent_messages_and_protected_fields():
    protected_values = {
        "selected_papers": [{"paper_id": "paper-1"}],
        "evidence_levels": {"paper-1": "full_text"},
        "reading_notes": [{"paper_id": "paper-1"}],
        "literature_matrix": [{"paper_id": "paper-1"}],
        "draft_report": "# Draft",
        "human_feedback": "重点比较方法",
        "memory_context": "历史研究",
        "run_id": "run-compress",
        "checkpoint": {"id": "checkpoint-1"},
    }
    state = {
        **deepcopy(protected_values),
        "research_topic": "RAG evaluation",
        "messages": [
            {"role": "user", "content": f"message-{index}"}
            for index in range(20)
        ],
        "tool_results": [
            {
                "tool_name": "search",
                "status": "success" if index % 2 == 0 else "failed",
                "error": "network" if index % 2 else None,
                "metadata": {"index": index},
            }
            for index in range(45)
        ],
    }

    patch = compress_before_writer(state)
    merged = {**state, **patch}

    assert len(merged["messages"]) == 8
    assert merged["messages"][0]["content"] == "message-12"
    assert merged["conversation_summary"]["archived_messages"]
    assert len(merged["tool_results"]) <= 20
    assert {item["action"] for item in merged["context_compression_log"]} == {
        "summarize_old_messages",
        "trim_tool_results",
    }
    assert all(
        item["estimated_tokens_before"] > 0
        and item["estimated_tokens_after"] > 0
        for item in merged["context_compression_log"]
    )
    for field in PROTECTED_STATE_FIELDS:
        assert merged.get(field) == protected_values[field]


def test_compression_log_does_not_store_full_payloads():
    state = {
        "messages": [{"role": "user", "content": "secret" * 1000}] * 9,
        "research_topic": "test",
    }

    patch = compress_before_writer(state)
    log_text = str(patch["context_compression_log"])

    assert "secret" not in log_text
    assert patch["context_compression_log"][0]["protected_fields_preserved"] is True


def test_reading_node_triggers_long_text_compression(monkeypatch):
    long_text = "Method experiment result limitation. " * 1000
    paper = {
        "paper_id": "paper-node-long",
        "title": "Node Long Paper",
        "evidence_level": "full_text",
    }
    monkeypatch.setattr(
        nodes,
        "attach_remote_fulltexts",
        lambda state: {
            "selected_papers": [paper],
            "evidence_levels": {"paper-node-long": "full_text"},
            "parsed_papers": {"paper-node-long": long_text},
            "parsed_paper_pages": {"paper-node-long": [{"page": 1, "text": long_text}]},
            "reading_warnings": [],
            "fulltext_required_papers": [],
        },
    )
    monkeypatch.setattr(
        nodes,
        "reading_agent_node",
        lambda context: {
            "paper_notes": {
                "paper-node-long": {
                    "paper_id": "paper-node-long",
                    "method": "test method",
                }
            },
            "reading_notes": [{"paper_id": "paper-node-long", "method": "test method"}],
            "current_step": "reading",
            "active_agent": "reading_agent",
            "next_node": "literature_matrix",
        },
    )

    result = nodes.reading_node({"research_topic": "diagnosis", "selected_papers": [paper]})

    assert result["selected_papers"][0]["text_compressed"] is True
    assert result["context_compression_log"][-1]["stage"] == "after_reading"


def test_writer_node_triggers_message_compression(monkeypatch):
    monkeypatch.setattr(
        nodes,
        "writer_agent_node",
        lambda context: {
            "draft_outline": "# Outline",
            "draft_report": "# Report",
            "current_step": "writing",
            "active_agent": "writer_agent",
            "next_node": "critic_agent",
        },
    )
    state = {
        "research_topic": "RAG evaluation",
        "messages": [{"role": "user", "content": str(index)} for index in range(12)],
        "selected_papers": [{"paper_id": "paper-1"}],
        "evidence_levels": {"paper-1": "full_text"},
        "reading_notes": [{"paper_id": "paper-1"}],
        "literature_matrix": [{"paper_id": "paper-1"}],
    }

    result = nodes.writer_node(state)

    assert len(result["messages"]) == 8
    assert result["context_compression_log"][-1]["stage"] == "before_writer"
