from langgraph.graph import END

from app.graph.state import AgentState


def route_after_input(state: AgentState) -> str:
    if state.get("error"):
        return "final_report"
    return "memory_read"


def route_after_memory_read(state: AgentState) -> str:
    return state.get("next_node", "supervisor_agent")


def route_after_supervisor(state: AgentState) -> str:
    return state.get("next_node", "query_planner_agent")


def route_after_query_planner(state: AgentState) -> str:
    return state.get("next_node", "tool_router")


def route_after_tool_router(state: AgentState) -> str:
    return state.get("next_node", "literature_search_tool")


def route_after_search(state: AgentState) -> str:
    return state.get("next_node", "deterministic_processing")


def route_after_processing(state: AgentState) -> str:
    return state.get("next_node", "evidence_grading")


def route_after_evidence_grading(state: AgentState) -> str:
    return state.get("next_node", "human_review")


def route_after_reading(state: AgentState) -> str:
    return state.get("next_node", "literature_matrix")


def route_after_literature_matrix(state: AgentState) -> str:
    return state.get("next_node", "human_review")


def route_after_evidence_synthesis(state: AgentState) -> str:
    return state.get("next_node", "writer_agent")


def route_after_writer(state: AgentState) -> str:
    return state.get("next_node", "human_review")


def route_after_critic(state: AgentState) -> str:
    return state.get("next_node", "final_report")


def route_after_human_review(state: AgentState) -> str:
    next_node = state.get("next_node", "end")
    return END if next_node == "end" else next_node


def route_after_human_config_review(state: AgentState) -> str:
    next_node = state.get("next_node", "end")
    return END if next_node == "end" else next_node


def route_after_pdf_parse(state: AgentState) -> str:
    return state.get("next_node", "reading_agent")


def route_after_final_report(state: AgentState) -> str:
    return state.get("next_node", "evaluation")


def route_after_evaluation(state: AgentState) -> str:
    return state.get("next_node", "memory_write")


def route_after_memory_write(state: AgentState) -> str:
    next_node = state.get("next_node", "human_review")
    return END if next_node == "end" else next_node
