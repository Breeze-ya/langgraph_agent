from app.graph import nodes


def test_literature_matrix_continues_without_human_review():
    state = {
        "selected_papers": [
            {
                "paper_id": "paper-1",
                "title": "Paper One",
                "source": "arxiv",
                "evidence_level": "abstract_only",
            }
        ],
        "evidence_levels": {"paper-1": "abstract_only"},
        "paper_notes": {
            "paper-1": {
                "paper_id": "paper-1",
                "research_problem": "fault diagnosis",
                "method": "transformer",
            }
        },
    }

    result = nodes.literature_matrix_node(state)

    assert result["literature_matrix"]
    assert result["next_node"] == "evidence_synthesis"
    assert result.get("requires_user_action") is not True
    assert result.get("review_type") is None


def test_writer_continues_to_critic_without_outline_review(monkeypatch):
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

    result = nodes.writer_node(
        {
            "research_topic": "RAG evaluation",
            "selected_papers": [{"paper_id": "paper-1"}],
            "evidence_levels": {"paper-1": "full_text"},
            "literature_matrix": [{"paper_id": "paper-1"}],
        }
    )

    assert result["draft_outline"] == "# Outline"
    assert result["next_node"] == "critic_agent"
    assert result.get("requires_user_action") is not True
    assert result.get("review_type") is None
