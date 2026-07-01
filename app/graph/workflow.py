from langgraph.graph import END, StateGraph
from uuid import uuid4

from app.checkpoint.manager import CheckpointManager
from app.evaluation.ablation_config import get_ablation_config
from app.graph.edges import (
    route_after_input,
    route_after_critic,
    route_after_evidence_grading,
    route_after_evidence_synthesis,
    route_after_evaluation,
    route_after_human_config_review,
    route_after_human_review,
    route_after_literature_matrix,
    route_after_memory_read,
    route_after_memory_write,
    route_after_pdf_parse,
    route_after_processing,
    route_after_query_planner,
    route_after_reading,
    route_after_search,
    route_after_supervisor,
    route_after_tool_router,
    route_after_writer,
    route_after_final_report,
)
from app.graph.nodes import (
    critic_node,
    deterministic_processing_node,
    evidence_grading_node,
    evidence_synthesis_node,
    evaluation_node,
    final_node,
    human_config_review_node,
    human_review_node,
    input_node,
    literature_search_node,
    literature_matrix_node,
    memory_read_node,
    memory_write_node,
    pdf_parse_node,
    query_planner_node,
    reading_node,
    supervisor_node,
    tool_router_node,
    writer_node,
)
from app.graph.state import AgentState
from app.memory.short_term import merge_short_term_memory
from app.observability.node_timing import execute_node_with_timing
from app.storage.sqlite_store import SQLiteStateStore


CHECKPOINT_MANAGER = CheckpointManager()


def _checkpointed(node_name: str, node_func):
    def wrapped(state: AgentState) -> AgentState:
        merged_state = execute_node_with_timing(node_name, node_func, state)
        checkpoint_id = CHECKPOINT_MANAGER.save_checkpoint(merged_state, node_name)
        checkpoint_ids = list(merged_state.get("checkpoint_ids", [])) + [checkpoint_id]
        return {
            **merged_state,
            "latest_checkpoint_id": checkpoint_id,
            "checkpoint_ids": checkpoint_ids,
        }

    return wrapped


NODE_FUNCTIONS = {
    "input": input_node,
    "memory_read": memory_read_node,
    "supervisor_agent": supervisor_node,
    "query_planner_agent": query_planner_node,
    "tool_router": tool_router_node,
    "literature_search_tool": literature_search_node,
    "deterministic_processing": deterministic_processing_node,
    "evidence_grading": evidence_grading_node,
    "human_review": human_review_node,
    "pdf_parse_tool": pdf_parse_node,
    "reading_agent": reading_node,
    "literature_matrix": literature_matrix_node,
    "evidence_synthesis": evidence_synthesis_node,
    "writer_agent": writer_node,
    "critic_agent": critic_node,
    "human_config_review": human_config_review_node,
    "final_report": final_node,
    "evaluation": evaluation_node,
    "memory_write": memory_write_node,
}


ROUTE_FUNCTIONS = {
    "input": route_after_input,
    "memory_read": route_after_memory_read,
    "supervisor_agent": route_after_supervisor,
    "query_planner_agent": route_after_query_planner,
    "tool_router": route_after_tool_router,
    "literature_search_tool": route_after_search,
    "deterministic_processing": route_after_processing,
    "evidence_grading": route_after_evidence_grading,
    "human_review": route_after_human_review,
    "pdf_parse_tool": route_after_pdf_parse,
    "reading_agent": route_after_reading,
    "literature_matrix": route_after_literature_matrix,
    "evidence_synthesis": route_after_evidence_synthesis,
    "writer_agent": route_after_writer,
    "critic_agent": route_after_critic,
    "human_config_review": route_after_human_config_review,
    "final_report": route_after_final_report,
    "evaluation": route_after_evaluation,
    "memory_write": route_after_memory_write,
}


def build_workflow():
    graph = StateGraph(AgentState)

    for node_name, node_func in NODE_FUNCTIONS.items():
        graph.add_node(node_name, _checkpointed(node_name, node_func))

    graph.set_entry_point("input")
    graph.add_conditional_edges("input", route_after_input)
    graph.add_conditional_edges("memory_read", route_after_memory_read)
    graph.add_conditional_edges("supervisor_agent", route_after_supervisor)
    graph.add_conditional_edges("query_planner_agent", route_after_query_planner)
    graph.add_conditional_edges("tool_router", route_after_tool_router)
    graph.add_conditional_edges("literature_search_tool", route_after_search)
    graph.add_conditional_edges("deterministic_processing", route_after_processing)
    graph.add_conditional_edges("evidence_grading", route_after_evidence_grading)
    graph.add_conditional_edges("reading_agent", route_after_reading)
    graph.add_conditional_edges("literature_matrix", route_after_literature_matrix)
    graph.add_conditional_edges("evidence_synthesis", route_after_evidence_synthesis)
    graph.add_conditional_edges("writer_agent", route_after_writer)
    graph.add_conditional_edges("critic_agent", route_after_critic)
    graph.add_conditional_edges("human_review", route_after_human_review)
    graph.add_conditional_edges("human_config_review", route_after_human_config_review)
    graph.add_conditional_edges("pdf_parse_tool", route_after_pdf_parse)
    graph.add_conditional_edges("final_report", route_after_final_report)
    graph.add_conditional_edges("evaluation", route_after_evaluation)
    graph.add_conditional_edges("memory_write", route_after_memory_write)

    return graph.compile()


def run_workflow(
    research_topic: str,
    ablation_variant: str = "full",
    use_zotero_mcp: bool = False,
) -> AgentState:
    workflow = build_workflow()
    run_id = str(uuid4())
    ablation_config = get_ablation_config(ablation_variant)
    state = workflow.invoke(
        {
            "research_topic": research_topic,
            "run_id": run_id,
            "ablation_variant": ablation_config.variant_id,
            "ablation_config": ablation_config.model_dump(),
            "use_zotero_mcp": use_zotero_mcp,
        }
    )
    run_id = SQLiteStateStore().save_run(state)
    return {**state, "run_id": run_id}


def continue_workflow_from_state(
    state: AgentState,
    start_node: str | None = None,
    state_updates: dict | None = None,
    max_steps: int = 50,
) -> AgentState:
    current_state = merge_short_term_memory(state, state_updates)
    node_name = start_node or current_state.get("next_node", "human_review")
    for _ in range(max_steps):
        if node_name == END or node_name == "end":
            break
        node_func = NODE_FUNCTIONS[node_name]
        current_state = execute_node_with_timing(node_name, node_func, current_state)
        checkpoint_id = CHECKPOINT_MANAGER.save_checkpoint(current_state, node_name)
        current_state["latest_checkpoint_id"] = checkpoint_id
        current_state["checkpoint_ids"] = list(current_state.get("checkpoint_ids", [])) + [
            checkpoint_id
        ]
        route_func = ROUTE_FUNCTIONS.get(node_name)
        if route_func is None:
            break
        next_node = route_func(current_state)
        if next_node == END:
            break
        node_name = next_node

    run_id = SQLiteStateStore().save_run(current_state)
    return {**current_state, "run_id": run_id}
