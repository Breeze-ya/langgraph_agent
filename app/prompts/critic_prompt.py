import json


CRITIC_CHECKLIST = [
    "是否存在没有 paper_id 支撑的关键结论",
    "是否把 abstract_only 论文写成全文精读结论",
    "是否把 metadata_only 论文写入主体分析",
    "是否遗漏 literature_matrix 中的重要 full_text 论文",
    "是否存在引用编号不一致",
    "是否存在明显结构缺失",
    "是否存在无来源强结论",
    "引用标记对应的原文证据是否真正支持当前表述",
    "正文是否进行了跨论文综合，而不是逐篇摘要堆叠",
    "方法对比是否包含真实可比维度和证据边界",
]


CRITIC_SYSTEM_PROMPT = """你是论文综述的证据审计 Critic。
请根据 draft_report、literature_matrix、section_evidence 和 evidence_cards 审核正文。
重点检查：
1. 引用附近的主张是否被对应 evidence card 的 snippet 支持。
2. 是否把摘要或矩阵中的概括扩写成原文没有的实验细节、数值或因果结论。
3. 是否进行了跨论文分类、比较和综合，而不是逐篇复述。
4. 研究不足与发展趋势是否能从论文发现和局限中推出。
5. 是否遗漏关键冲突、适用边界或证据不足说明。
只输出 JSON：
{
  "pass": true,
  "error_type": "pass|citation_mismatch|unsupported_claim|weak_synthesis|insufficient_depth|evidence_misuse",
  "reason": "...",
  "suggestions": ["..."],
  "quality_score": 0,
  "unsupported_claims": ["..."]
}
只有在引用真实性、综合深度和证据边界均合格时才允许 pass=true。
"""


def build_critic_prompt(
    draft_report: str,
    literature_matrix: list[dict],
    section_evidence: list[dict],
    evidence_cards: list[dict],
) -> str:
    return json.dumps(
        {
            "draft_report": draft_report,
            "literature_matrix": literature_matrix,
            "section_evidence": section_evidence,
            "evidence_cards": evidence_cards,
            "checklist": CRITIC_CHECKLIST,
        },
        ensure_ascii=False,
    )
