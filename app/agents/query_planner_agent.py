from pydantic import ValidationError

from app.graph.state import AgentState
from app.llm.client import invoke_json
from app.prompts.query_planner_prompt import (
    QUERY_PLANNER_SYSTEM_PROMPT,
    build_query_planner_prompt,
)
from app.tools.config_check_tool import require_config
from app.tools.schemas import QueryPlan


def _normalize_topic(topic: str) -> str:
    return " ".join(topic.strip().split())


def _call_llm_for_plan(user_prompt: str) -> dict:
    return invoke_json(
        system_prompt=QUERY_PLANNER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        temperature=0.2,
    )


def _clean_items(items: list[str], limit: int | None = None) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in items:
        normalized = " ".join(str(item).split())
        key = normalized.lower()
        if normalized and key not in seen:
            cleaned.append(normalized)
            seen.add(key)
        if limit and len(cleaned) >= limit:
            break
    return cleaned


def query_planner_agent_node(state: AgentState) -> AgentState:
    """Generate executable paper-search queries through an LLM-backed planner."""
    research_topic = _normalize_topic(state.get("research_topic", ""))
    if not research_topic:
        return {
            "current_step": "query_planning",
            "active_agent": "query_planner_agent",
            "next_node": "final_report",
            "error": "缺少 research_topic，无法生成检索式。",
        }

    config_state = require_config(
        state=state,
        required_env_vars=["LLM_API_KEY"],
        current_node="query_planner_agent",
        resume_node="query_planner_agent",
    )
    if config_state.get("config_required"):
        return {
            **config_state,
            "search_queries": [],
            "config_message": (
                "Query Planner Agent 需要调用 LLM 生成检索式，"
                "但当前未检测到 LLM_API_KEY。请在 .env 或系统环境变量中配置后继续。"
            ),
        }

    prompt = build_query_planner_prompt(
        research_topic=research_topic,
        user_keywords=state.get("user_keywords"),
        year_range=state.get("year_range"),
        max_papers=state.get("max_papers"),
        memory_context=state.get("memory_context"),
    )
    try:
        raw_plan = _call_llm_for_plan(prompt)
        plan = QueryPlan(
            search_plan=_clean_items(raw_plan.get("search_plan", [])),
            search_queries=_clean_items(raw_plan.get("search_queries", []), limit=8),
        )
    except (TimeoutError, KeyError, ValueError, ValidationError, Exception) as exc:
        return {
            "current_step": "query_planning_failed",
            "active_agent": "query_planner_agent",
            "next_node": "final_report",
            "error": f"Query Planner Agent 调用 LLM 失败：{exc}",
        }

    return {
        "messages": state.get("messages", [])
        + [
            {
                "role": "assistant",
                "name": "query_planner_agent",
                "content": "已通过 LLM 生成结构化检索计划和检索式。",
            }
        ],
        "api_key_status": config_state.get("api_key_status", {}),
        "search_plan": plan.search_plan,
        "search_queries": plan.search_queries,
        "current_step": "query_planning",
        "active_agent": "query_planner_agent",
        "next_node": "tool_router",
    }
