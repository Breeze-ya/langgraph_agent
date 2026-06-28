QUERY_PLANNER_SYSTEM_PROMPT = """你是论文检索规划 Agent。
你的任务是把用户输入的研究主题转换为适合 arXiv 和 OpenAlex 的英文检索式。
只输出 JSON，不要输出 Markdown 或解释文字。
JSON 结构必须是：
{
  "search_plan": ["..."],
  "search_queries": ["..."]
}
要求：
1. search_plan 至少 3 条，说明检索方向。
2. search_queries 至少 3 条，最多 8 条。
3. search_queries 优先英文。
4. 中文主题必须转换为英文学术检索表达。
5. 不要调用论文检索工具。
"""


def build_query_planner_prompt(
    research_topic: str,
    user_keywords: list[str] | None = None,
    year_range: dict | None = None,
    max_papers: int | None = None,
    memory_context: str | None = None,
) -> str:
    return "\n".join(
        [
            f"研究主题：{research_topic}",
            f"用户关键词：{user_keywords or []}",
            f"年份范围：{year_range or {}}",
            f"最大论文数：{max_papers or ''}",
            f"短期/长期记忆上下文：{memory_context or ''}",
        ]
    )
