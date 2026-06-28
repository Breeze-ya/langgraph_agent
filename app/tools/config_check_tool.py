import os

from app.config.env import load_env_file
from app.graph.state import AgentState
from app.tools.schemas import ToolResult


def missing_env_vars(required_env_vars: list[str]) -> list[str]:
    load_env_file()
    return [name for name in required_env_vars if not os.getenv(name)]


def check_required_env(
    required_env_vars: list[str],
    tool_name: str,
) -> ToolResult:
    missing = missing_env_vars(required_env_vars)
    if missing:
        return ToolResult(
            tool_name=tool_name,
            status="failed",
            result={},
            error=f"缺少必要配置：{', '.join(missing)}",
            metadata={
                "error_type": "config_required",
                "missing_env_vars": missing,
            },
        )

    return ToolResult(
        tool_name=tool_name,
        status="success",
        result={"configured": True},
        metadata={"missing_env_vars": []},
    )


def require_config(
    state: AgentState,
    required_env_vars: list[str],
    current_node: str,
    resume_node: str,
) -> AgentState:
    missing = missing_env_vars(required_env_vars)
    api_key_status = {
        name: name not in missing for name in required_env_vars
    }
    if not missing:
        return {"api_key_status": api_key_status}

    return {
        "current_step": "config_required",
        "active_agent": current_node,
        "next_node": "human_config_review",
        "requires_user_action": True,
        "config_required": True,
        "api_key_status": api_key_status,
        "missing_api_keys": missing,
        "config_message": (
            f"{current_node} 需要配置 {', '.join(missing)}。"
            "请配置完成后继续执行。"
        ),
        "resume_node": resume_node,
    }
