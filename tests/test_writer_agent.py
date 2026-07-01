from app.agents.writer_agent import (
    _append_reference_list,
    _build_writing_context,
    writer_agent_node,
)
from app.prompts.writer_prompt import build_writer_prompt


def _sample_matrix(level: str = "full_text") -> list[dict]:
    return [
        {
            "paper_id": "paper_writer_001",
            "title": "RAG Evaluation Study",
            "year": 2024,
            "source": "arxiv",
            "evidence_level": level,
            "task": "Evaluate retrieval augmented generation systems",
            "method": "Benchmark comparison",
            "dataset": "RAGBench",
            "metrics": "faithfulness and answer relevance",
            "findings": "RAG evaluation should combine retrieval and generation metrics",
            "limitations": "Limited benchmark scope",
            "role_in_survey": (
                "重点精读论文，可用于方法、实验和结论分析"
                if level == "full_text"
                else "用于趋势分析或主题归类，不用于深度实验评价"
            ),
        }
    ]


def test_writer_agent_requires_literature_matrix():
    state = writer_agent_node({"literature_matrix": []})

    assert state["next_node"] == "final_report"
    assert "literature_matrix 为空" in state["error"]
    assert "draft_outline" not in state
    assert "draft_report" not in state


def test_writer_agent_requires_llm_api_key(monkeypatch):
    monkeypatch.setenv("APP_DISABLE_DOTENV", "1")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    state = writer_agent_node(
        {
            "research_topic": "RAG evaluation",
            "literature_matrix": _sample_matrix(),
            "evidence_levels": {"paper_writer_001": "full_text"},
        }
    )

    assert state["config_required"] is True
    assert state["next_node"] == "human_config_review"
    assert state["resume_node"] == "writer_agent"
    assert state["draft_outline"] == ""
    assert state["draft_report"] == ""


def test_writer_context_contains_comparison_materials():
    context = _build_writing_context(_sample_matrix())

    assert context["paper_count"] == 1
    assert context["evidence_counts"] == {"full_text": 1}
    assert "研究任务" in context["comparison_dimensions"]
    assert "Benchmark comparison" in context["method_routes"]
    assert context["reference_entries"]


def test_append_reference_list_adds_missing_references():
    report = "# RAG Evaluation\n\n## 1. 研究背景\n已有研究关注 RAG。"

    updated = _append_reference_list(report, _sample_matrix())

    assert "## 8. 参考文献" in updated
    assert "RAG Evaluation Study" in updated
    assert "[full_text: paper_writer_001]" in updated


def test_writer_prompt_contains_original_evidence_packages():
    prompt = build_writer_prompt(
        research_topic="RAG evaluation",
        literature_matrix=_sample_matrix(),
        evidence_levels={"paper_writer_001": "full_text"},
        evidence_cards=[
            {
                "evidence_id": "ev_001",
                "paper_id": "paper_writer_001",
                "page": 6,
                "snippet": "The experiment uses RAGBench.",
            }
        ],
        section_evidence=[
            {
                "section": "方法对比",
                "paper_ids": ["paper_writer_001"],
                "evidence_cards": [
                    {
                        "paper_id": "paper_writer_001",
                        "page": 6,
                        "snippet": "The experiment uses RAGBench.",
                    }
                ],
            }
        ],
    )

    assert "The experiment uses RAGBench." in prompt
    assert '"section": "方法对比"' in prompt


def test_writer_agent_generates_outline_and_report_with_real_llm():
    state = writer_agent_node(
        {
            "research_topic": "RAG evaluation",
            "literature_matrix": _sample_matrix(),
            "evidence_levels": {"paper_writer_001": "full_text"},
        }
    )

    assert state["current_step"] == "writing"
    assert state["next_node"] == "critic_agent"
    assert state["draft_outline"]
    assert state["draft_report"]
    assert "[full_text: paper_writer_001]" in state["draft_report"]


def test_writer_agent_keeps_abstract_only_out_of_deep_experimental_analysis():
    state = writer_agent_node(
        {
            "research_topic": "RAG evaluation",
            "literature_matrix": _sample_matrix(level="abstract_only"),
            "evidence_levels": {"paper_writer_001": "abstract_only"},
        }
    )

    assert state["draft_report"]
    assert "[abstract_only: paper_writer_001]" in state["draft_report"]
    assert "深度实验分析" not in state["draft_report"]


def test_writer_archives_previous_critic_result_after_successful_revision(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setattr(
        "app.agents.writer_agent._call_llm_for_draft",
        lambda prompt: {
            "draft_outline": "# 修订大纲",
            "draft_report": "# 修订报告\n## 6. 研究不足\n已修订。\n## 7. 发展趋势\n已修订。\n## 8. 参考文献",
        },
    )
    previous_result = {
        "pass": False,
        "error_type": "unsupported_claim",
        "reason": "旧稿存在无证据结论。",
        "suggestions": ["删除该结论。"],
    }

    state = writer_agent_node(
        {
            "research_topic": "RAG evaluation",
            "literature_matrix": _sample_matrix(),
            "evidence_levels": {"paper_writer_001": "full_text"},
            "reflection_result": previous_result,
            "revision_suggestions": ["删除该结论。"],
            "critic_mode": "llm_evidence_review",
            "draft_report": "# 旧稿",
        }
    )

    assert state["reflection_result"] == {}
    assert state["revision_suggestions"] == []
    assert state["critic_history"][0]["result"] == previous_result
