from app.agents.critic_agent import critic_agent_node


def _matrix(level: str = "full_text") -> list[dict]:
    return [
        {
            "paper_id": "paper_001",
            "title": "RAG Evaluation Study",
            "evidence_level": level,
        }
    ]


def _passing_report() -> str:
    return """
# RAG Evaluation
## 1. 研究背景
RAG evaluation requires both retrieval and generation assessment [full_text: paper_001]。
## 2. 文献检索与证据分级说明
本文仅使用带证据标记的结论 [full_text: paper_001]。
## 3. 研究方向分类
评价方向包括忠实性与相关性 [full_text: paper_001]。
## 4. 代表性论文分析
RAG Evaluation Study 可作为方法分析依据 [full_text: paper_001]。
## 5. 方法对比
不同方法需要统一指标 [full_text: paper_001]。
## 6. 研究不足
现有评估仍存在覆盖范围不足的问题 [full_text: paper_001]。
## 7. 发展趋势
未来趋势是多维度自动评估 [full_text: paper_001]。
## 8. 参考文献
- RAG Evaluation Study [full_text: paper_001]
"""


def test_critic_agent_fails_without_draft_report():
    state = critic_agent_node({"literature_matrix": _matrix()})

    assert state["reflection_result"]["pass"] is False
    assert state["reflection_result"]["error_type"] == "structure_error"
    assert state["next_node"] == "writer_agent"


def test_critic_agent_detects_abstract_only_deep_analysis():
    report = """
# RAG Evaluation
## 6. 研究不足
无。
## 7. 发展趋势
无。
## 8. 参考文献
RAG Evaluation Study 是重点精读论文，可用于实验分析 [abstract_only: paper_001]。
"""
    state = critic_agent_node(
        {
            "draft_report": report,
            "literature_matrix": _matrix(level="abstract_only"),
        }
    )

    assert state["reflection_result"]["pass"] is False
    assert state["reflection_result"]["error_type"] == "evidence_misuse"
    assert state["revision_suggestions"]


def test_critic_agent_detects_unsupported_strong_claim():
    report = """
# RAG Evaluation
## 6. 研究不足
无。
## 7. 发展趋势
本方法性能最好。
## 8. 参考文献
RAG Evaluation Study [full_text: paper_001]。
"""
    state = critic_agent_node(
        {
            "draft_report": report,
            "literature_matrix": _matrix(level="full_text"),
        }
    )

    assert state["reflection_result"]["pass"] is False
    assert state["reflection_result"]["error_type"] == "unsupported_claim"


def test_critic_agent_passes_supported_report():
    state = critic_agent_node(
        {
            "draft_report": _passing_report(),
            "literature_matrix": _matrix(level="full_text"),
        }
    )

    assert state["reflection_result"]["pass"] is True
    assert state["reflection_result"]["error_type"] == "pass"
    assert state["next_node"] == "final_report"


def test_critic_agent_rejects_unknown_citation():
    report = _passing_report().replace(
        "[full_text: paper_001]。",
        "[full_text: unknown_paper]。",
        1,
    )

    state = critic_agent_node(
        {"draft_report": report, "literature_matrix": _matrix(level="full_text")}
    )

    assert state["reflection_result"]["pass"] is False
    assert state["reflection_result"]["error_type"] == "citation_mismatch"


def test_critic_agent_ignores_citation_format_placeholder():
    report = _passing_report().replace(
        "本文仅使用带证据标记的结论 [full_text: paper_001]。",
        "证据引用采用 [full_text: paper_id] 格式；正文引用真实论文 "
        "[full_text: paper_001]。",
    )

    state = critic_agent_node(
        {"draft_report": report, "literature_matrix": _matrix(level="full_text")}
    )

    assert state["reflection_result"]["pass"] is True
    assert state["next_node"] == "final_report"


def test_critic_agent_uses_semantic_evidence_review(monkeypatch):
    monkeypatch.setattr(
        "app.agents.critic_agent._run_semantic_review",
        lambda state: {
            "pass": False,
            "error_type": "citation_mismatch",
            "reason": "正文声称性能提升，但原文证据卡没有提供该结果。",
            "suggestions": ["删除性能提升表述。"],
            "quality_score": 55,
            "unsupported_claims": ["性能提升"],
        },
    )

    state = critic_agent_node(
        {
            "draft_report": _passing_report(),
            "literature_matrix": _matrix(level="full_text"),
            "evidence_cards": [{"paper_id": "paper_001", "snippet": "A benchmark is introduced."}],
        }
    )

    assert state["reflection_result"]["pass"] is False
    assert state["critic_mode"] == "llm_evidence_review"
    assert state["reflection_result"]["quality_score"] == 55
