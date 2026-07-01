import json


EVALUATION_JUDGE_SYSTEM_PROMPT = """你是独立于 Writer 和 Critic 的论文综述质量评估员。
你只能根据给定的最终报告、文献矩阵和原文证据卡评分，不能使用外部常识补全证据。

评分维度：
1. groundedness_score：报告中的方法、实验、数值和结论是否得到对应 evidence card 支持。
2. synthesis_score：是否进行了跨论文分类、比较、冲突分析和综合，而不是逐篇摘要。
3. coverage_score：关键论文与关键证据是否在报告中得到合理覆盖。
4. hallucination_risk_score：0 表示未发现无证据扩写，100 表示存在严重幻觉风险。

只输出 JSON：
{
  "passed": true,
  "groundedness_score": 0,
  "synthesis_score": 0,
  "coverage_score": 0,
  "hallucination_risk_score": 0,
  "unsupported_claims": [
    {"claim": "...", "reason": "...", "paper_ids": ["..."]}
  ],
  "strengths": ["..."],
  "recommendations": ["..."]
}

passed=true 要求 groundedness、synthesis、coverage 均不低于 75，且 hallucination_risk 不高于 20。
"""


def build_evaluation_judge_prompt(state: dict) -> str:
    cards = [
        {
            "evidence_id": card.get("evidence_id"),
            "paper_id": card.get("paper_id"),
            "evidence_level": card.get("evidence_level"),
            "page": card.get("page"),
            "section": card.get("section"),
            "snippet": str(card.get("snippet") or "")[:900],
        }
        for card in state.get("evidence_cards", [])[:30]
        if isinstance(card, dict)
    ]
    matrix = [
        {
            key: row.get(key)
            for key in (
                "paper_id",
                "title",
                "evidence_level",
                "task",
                "method",
                "metrics",
                "findings",
                "limitations",
            )
        }
        for row in state.get("literature_matrix", [])[:20]
        if isinstance(row, dict)
    ]
    return json.dumps(
        {
            "research_topic": state.get("research_topic", ""),
            "final_report": str(state.get("final_report") or "")[:24000],
            "literature_matrix": matrix,
            "evidence_cards": cards,
        },
        ensure_ascii=False,
    )
