from app.graph.state import AgentState


def supervisor_agent_node(state: AgentState) -> AgentState:
    """Create the first deterministic task plan for the research topic."""
    research_topic = state.get("research_topic", "").strip()
    if not research_topic:
        return {
            "current_step": "input_validation",
            "active_agent": "supervisor_agent",
            "next_node": "final_report",
            "error": "请先输入研究主题。",
        }

    return {
        "messages": state.get("messages", [])
        + [
            {
                "role": "assistant",
                "name": "supervisor_agent",
                "content": f"已为研究主题生成检索任务计划：{research_topic}",
            }
        ],
        "search_plan": [
            "扩展研究主题关键词",
            "检索相关论文",
            "去重和筛选论文",
            "输出初步文献列表",
        ],
        "current_step": "supervisor_planning",
        "active_agent": "supervisor_agent",
        "next_node": "query_planner_agent",
    }
