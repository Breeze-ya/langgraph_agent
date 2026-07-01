from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from app.agents.critic_agent import critic_agent_node
from app.agents.query_planner_agent import query_planner_agent_node
from app.agents.reading_agent import reading_agent_node
from app.agents.supervisor_agent import supervisor_agent_node
from app.agents.writer_agent import writer_agent_node
from app.evaluation.repository import EvaluationRepository
from app.evaluation.runner import EVALUATION_VERSION, evaluate_state
from app.evaluation.ablation_config import config_from_state
from app.graph.context_builders import (
    build_filter_context,
    build_memory_write_context,
    build_query_planner_context,
    build_reading_context,
    build_reflection_context,
    build_search_context,
    build_supervisor_context,
    build_writer_context,
)
from app.graph.state import AgentState
from app.hitl.review import apply_config_action, apply_human_action, build_review_state
from app.literature.evidence import apply_evidence_grading
from app.literature.matrix import build_literature_matrix
from app.memory.short_term import merge_short_term_memory
from app.memory.long_term import build_memory_candidates, search_long_term_memory
from app.memory.context_compressor import compress_before_writer, compress_long_paper_texts
from app.literature.evidence_cards import build_evidence_state
from app.tools.arxiv_search_tool import (
    search_arxiv_queries,
    search_arxiv_queries_async,
)
from app.tools.async_search import run_search_all_sources
from app.tools.openalex_search_tool import (
    lookup_openalex_metadata,
    lookup_openalex_metadata_async,
)
from app.tools.paper_dedup_tool import dedup_papers
from app.tools.paper_rank_tool import rank_papers
from app.tools.pdf_parse_tool import parse_pdf_text
from app.tools.remote_fulltext_tool import attach_remote_fulltexts
from app.tools.schemas import Paper, ToolResult
from app.tools.tool_router import route_tools
from app.tools.unpaywall_tool import (
    check_unpaywall_access,
    check_unpaywall_access_async,
)
from app.tools.zotero_mcp_tool import attach_zotero_fulltexts, search_zotero_queries


# 保留同步函数引用，兼容已有测试桩和第三方扩展；生产路径默认使用原生异步实现。
_ORIGINAL_SYNC_ARXIV_SEARCH = search_arxiv_queries
_ORIGINAL_SYNC_OPENALEX_METADATA = lookup_openalex_metadata
_ORIGINAL_SYNC_UNPAYWALL_LOOKUP = check_unpaywall_access


def input_node(state: AgentState) -> AgentState:
    topic = state.get("research_topic", "").strip()
    updates: AgentState = {
        "research_topic": topic,
        "messages": state.get("messages", [])
        + [{"role": "user", "content": topic}],
        "current_step": "input_received",
        "active_agent": "input_node",
        "next_node": "supervisor_agent",
    }
    return merge_short_term_memory(state, updates)


def supervisor_node(state: AgentState) -> AgentState:
    return supervisor_agent_node(build_supervisor_context(state))


def memory_read_node(state: AgentState) -> AgentState:
    if not config_from_state(state).use_long_term_memory:
        return {
            "memory_context": "",
            "memory_matches": [],
            "memory_semantic_match_count": 0,
            "memory_warnings": [],
            "current_step": "memory_read_skipped",
            "active_agent": "memory_read_node",
            "next_node": "supervisor_agent",
        }
    try:
        search_result = search_long_term_memory(state.get("research_topic", ""))
        memory_context = search_result.context
        memory_matches = search_result.matched_research
        semantic_match_count = search_result.semantic_match_count
        warnings = list(state.get("memory_warnings", [])) + search_result.warnings
    except Exception as exc:
        memory_context = ""
        memory_matches = []
        semantic_match_count = 0
        warnings = list(state.get("memory_warnings", [])) + [
            f"长期记忆读取失败：{exc}"
        ]
    updates: AgentState = {
        "memory_context": memory_context,
        "memory_matches": memory_matches,
        "memory_semantic_match_count": semantic_match_count,
        "memory_warnings": warnings,
        "current_step": "memory_read",
        "active_agent": "memory_read_node",
        "next_node": "supervisor_agent",
    }
    if not memory_matches:
        return updates

    review_state = build_review_state(
        review_type="memory_reuse",
        review_message=(
            "发现相同或相近主题的历史研究。请先查看上次使用的论文和综述报告，"
            "确认是否将这些历史结果作为本次检索参考。"
        ),
        review_items=memory_matches,
        allowed_actions=["approve", "reject"],
    )
    return {
        **updates,
        **review_state,
        "current_step": "memory_reuse_review",
        "active_agent": "memory_read_node",
    }


def query_planner_node(state: AgentState) -> AgentState:
    return query_planner_agent_node(build_query_planner_context(state))


def tool_router_node(state: AgentState) -> AgentState:
    return route_tools(state)


def literature_search_node(state: AgentState) -> AgentState:
    context = build_search_context(state)
    queries = [query for query in context.get("search_queries", []) if query]
    topic = str(context.get("research_topic") or "").strip()
    if topic and topic not in queries:
        queries.append(topic)
    next_tools = context.get("next_tools") or [
        "arxiv_search_tool",
        "openalex_metadata_tool",
    ]
    local_papers: list[dict] = []
    local_tool_outputs: list[dict] = []
    search_warnings = list(state.get("search_warnings", []))
    # 候选论文来源固定为 arXiv；OpenAlex 只在检索后补齐匹配论文的元数据。
    sources = ["arxiv"]
    arxiv_search = (
        search_arxiv_queries_async
        if search_arxiv_queries is _ORIGINAL_SYNC_ARXIV_SEARCH
        else search_arxiv_queries
    )
    openalex_search = (
        lookup_openalex_metadata_async
        if lookup_openalex_metadata is _ORIGINAL_SYNC_OPENALEX_METADATA
        else lookup_openalex_metadata
    )
    unpaywall_lookup = (
        check_unpaywall_access_async
        if check_unpaywall_access is _ORIGINAL_SYNC_UNPAYWALL_LOOKUP
        else check_unpaywall_access
    )
    max_results = int(context.get("max_papers") or 20)

    def run_arxiv_search() -> dict:
        return run_search_all_sources(
            queries,
            max_results=max_results,
            sources=sources,
            arxiv_search=arxiv_search,
            openalex_search=openalex_search,
            unpaywall_lookup=unpaywall_lookup,
            enable_openalex_metadata=config_from_state(state).use_openalex_metadata,
        )

    if context.get("use_zotero_mcp"):
        zotero_queries = []
        for query in [topic, *queries]:
            if query and query not in zotero_queries:
                zotero_queries.append(query)
        with ThreadPoolExecutor(max_workers=2) as executor:
            zotero_future = executor.submit(
                search_zotero_queries,
                zotero_queries[:2],
                max_results,
            )
            arxiv_future = executor.submit(run_arxiv_search)
            zotero_result = zotero_future.result()
            search_result = arxiv_future.result()
        local_tool_outputs.append(_tool_result_summary(zotero_result))
        if zotero_result.status == "success":
            local_papers = list(zotero_result.result)
        else:
            search_warnings.append(
                zotero_result.error or "Zotero MCP 本地检索失败，已继续使用 arXiv。"
            )
    else:
        search_result = run_arxiv_search()
    papers = [*local_papers, *search_result.get("results", [])]
    tool_outputs = [*local_tool_outputs, *search_result.get("tool_results", [])]
    tool_outputs.extend(
        {
            "tool_name": f"{error.get('source', 'unknown')}_tool",
            "status": "failed",
            "error": error.get("message"),
            "metadata": {
                "error_type": error.get("error_type"),
                "query": error.get("query"),
            },
        }
        for error in search_result.get("errors", [])
    )
    if not papers:
        return {
            "tool_outputs": tool_outputs,
            "tool_results": tool_outputs,
            "paper_candidates": [],
            "search_warnings": search_warnings,
            "current_step": "literature_search_failed",
            "active_agent": "literature_search_tool",
            "next_node": "final_report",
            "error": "真实论文检索未返回结果，请检查检索式、网络或工具配置。",
        }

    return {
        "paper_candidates": papers,
        "tool_outputs": tool_outputs,
        "tool_results": tool_outputs,
        "search_warnings": search_warnings,
        "current_step": "literature_search",
        "active_agent": "literature_search_tool",
        "next_node": "deterministic_processing",
    }


def human_config_review_node(state: AgentState) -> AgentState:
    return apply_config_action(state)


def deterministic_processing_node(state: AgentState) -> AgentState:
    context = build_filter_context(state)
    valid_papers = []
    for paper in context.get("paper_candidates", []):
        try:
            valid_papers.append(Paper(**paper))
        except Exception:
            continue

    deduped = dedup_papers(valid_papers)
    ranked = rank_papers(
        deduped,
        query=" ".join(context.get("search_queries", [])),
    )
    ranked_papers = [paper.model_dump() for paper in ranked]
    selected_papers = ranked_papers[:5]
    return {
        "ranked_papers": ranked_papers,
        "selected_papers": selected_papers,
        "current_step": "deterministic_processing",
        "active_agent": "deterministic_processing_node",
        "next_node": "evidence_grading",
    }


def evidence_grading_node(state: AgentState) -> AgentState:
    graded_state = apply_evidence_grading(state)
    review_state = build_review_state(
        review_type="selected_papers",
        review_message="请确认以下核心论文是否用于后续综述。",
        review_items=graded_state.get("selected_papers", []),
    )
    return {**graded_state, **review_state}


def reading_node(state: AgentState) -> AgentState:
    if not config_from_state(state).use_fulltext:
        abstract_state = _abstract_only_ablation_state(state)
        reading_state = reading_agent_node(build_reading_context(abstract_state))
        result_state = {**abstract_state, **reading_state}
        compression_patch = compress_long_paper_texts(result_state)
        return {**abstract_state, **reading_state, **compression_patch}
    zotero_state = (
        attach_zotero_fulltexts(state) if state.get("use_zotero_mcp") else {}
    )
    state_with_zotero = {**state, **zotero_state}
    fulltext_state = {
        **zotero_state,
        **attach_remote_fulltexts(state_with_zotero),
    }
    if fulltext_state.get("fulltext_required_papers"):
        review_state = build_review_state(
            review_type="fulltext_required",
            review_message=(
                "以下论文无法自动获取全文。请上传对应 PDF，"
                "或放弃使用这些论文后继续。"
            ),
            review_items=fulltext_state["fulltext_required_papers"],
            allowed_actions=["upload_pdf", "reject"],
        )
        return {
            **fulltext_state,
            **review_state,
            "current_step": "fulltext_required",
            "active_agent": "remote_fulltext_tool",
            "next_node": "human_review",
        }
    combined_state = {**state, **fulltext_state}
    reading_state = reading_agent_node(build_reading_context(combined_state))
    result_state = {**combined_state, **reading_state}
    compression_patch = compress_long_paper_texts(result_state)
    return {**fulltext_state, **reading_state, **compression_patch}


def _tool_result_summary(result: ToolResult) -> dict:
    result_count = len(result.result) if isinstance(result.result, (list, dict)) else 0
    return {
        "tool_name": result.tool_name,
        "status": result.status,
        "error": result.error,
        "metadata": {**result.metadata, "result_count": result_count},
    }


def literature_matrix_node(state: AgentState) -> AgentState:
    return build_literature_matrix(state)


def evidence_synthesis_node(state: AgentState) -> AgentState:
    return build_evidence_state(state)


def writer_node(state: AgentState) -> AgentState:
    compression_patch = compress_before_writer(state)
    compressed_state = {**state, **compression_patch}
    draft_state = writer_agent_node(build_writer_context(compressed_state))
    return {**compression_patch, **draft_state}


def critic_node(state: AgentState) -> AgentState:
    if not config_from_state(state).use_critic:
        return {
            "reflection_result": {
                "pass": True,
                "error_type": "ablation_skipped",
                "reason": "当前消融变体已关闭 Critic。",
                "suggestions": [],
            },
            "revision_suggestions": [],
            "current_step": "critic_skipped",
            "active_agent": "critic_agent",
            "next_node": "final_report",
            "critic_mode": "ablation_skipped",
        }
    return critic_agent_node(build_reflection_context(state))


def _abstract_only_ablation_state(state: AgentState) -> AgentState:
    selected = []
    evidence_levels = {}
    for paper in state.get("selected_papers", []):
        paper_id = str(paper.get("paper_id") or "")
        level = "abstract_only" if paper.get("abstract") else "metadata_only"
        evidence_levels[paper_id] = level
        selected.append(
            {
                **paper,
                "evidence_level": level,
                "fulltext_available": False,
            }
        )
    return {
        **state,
        "selected_papers": selected,
        "evidence_levels": evidence_levels,
        "parsed_papers": {},
        "parsed_paper_pages": {},
        "fulltext_required_papers": [],
        "reading_warnings": list(state.get("reading_warnings", []))
        + ["消融实验：已关闭全文获取，仅使用摘要。"],
    }


def human_review_node(state: AgentState) -> AgentState:
    return apply_human_action(state)


def pdf_parse_node(state: AgentState) -> AgentState:
    parsed_papers = dict(state.get("parsed_papers", {}))
    parsed_paper_pages = dict(state.get("parsed_paper_pages", {}))
    selected_papers = list(state.get("selected_papers", []))
    evidence_levels = dict(state.get("evidence_levels", {}))
    warnings = list(state.get("reading_warnings", []))
    upload_records = list(state.get("uploaded_pdfs", []))
    upload_records.extend(
        {
            "paper_id": f"local_pdf:{Path(pdf_path).stem}",
            "path": pdf_path,
            "title": Path(pdf_path).stem,
            "source": "local_pdf",
        }
        for pdf_path in state.get("uploaded_pdf_paths", [])
    )
    for record in upload_records:
        pdf_path = record.get("path", "")
        paper_id = record.get("paper_id") or f"local_pdf:{Path(pdf_path).stem}"
        result = parse_pdf_text(pdf_path, paper_id=paper_id)
        if result.status == "success":
            parsed_papers[paper_id] = result.result.get("text", "")
            parsed_paper_pages[paper_id] = result.result.get("pages", [])
            evidence_levels[paper_id] = "full_text"
            if _is_local_pdf_upload(record, selected_papers):
                selected_papers = _upsert_local_pdf_paper(
                    selected_papers,
                    record,
                    paper_id,
                    pdf_path,
                )
            else:
                selected_papers = [
                    {
                        **paper,
                        "local_pdf_path": pdf_path,
                        "fulltext_available": True,
                        "evidence_level": "full_text",
                    }
                    if paper.get("paper_id") == paper_id
                    else paper
                    for paper in selected_papers
                ]
        else:
            warnings.append(result.error or f"PDF 解析失败：{pdf_path}")
    return {
        "parsed_papers": parsed_papers,
        "parsed_paper_pages": parsed_paper_pages,
        "selected_papers": selected_papers,
        "evidence_levels": evidence_levels,
        "reading_warnings": warnings,
        "current_step": "pdf_parse",
        "active_agent": "pdf_parse_tool",
        "next_node": "reading_agent",
    }


def _is_local_pdf_upload(record: dict, selected_papers: list[dict]) -> bool:
    paper_id = record.get("paper_id", "")
    matched_existing = any(paper.get("paper_id") == paper_id for paper in selected_papers)
    return record.get("source") == "local_pdf" or not matched_existing


def _upsert_local_pdf_paper(
    selected_papers: list[dict],
    record: dict,
    paper_id: str,
    pdf_path: str,
) -> list[dict]:
    local_paper = {
        "paper_id": paper_id,
        "title": record.get("title") or Path(pdf_path).stem,
        "authors": record.get("authors", []),
        "year": record.get("year"),
        "abstract": record.get("abstract"),
        "doi": None,
        "arxiv_id": None,
        "source": "local_pdf",
        "url": None,
        "pdf_url": None,
        "citation_count": 0,
        "relevance_score": 0.0,
        "local_pdf_path": pdf_path,
        "fulltext_available": True,
        "evidence_level": "full_text",
    }
    updated = []
    replaced = False
    for paper in selected_papers:
        if paper.get("paper_id") == paper_id:
            updated.append({**paper, **local_paper})
            replaced = True
        else:
            updated.append(paper)
    if not replaced:
        updated.append(local_paper)
    return updated


def final_node(state: AgentState) -> AgentState:
    if state.get("error"):
        final_report = f"执行失败：{state['error']}"
    elif state.get("draft_report"):
        final_report = state["draft_report"]
    else:
        selected_papers = state.get("selected_papers", [])
        lines = ["# 初步论文列表", ""]
        for index, paper in enumerate(selected_papers, start=1):
            title = paper.get("title", "Untitled")
            year = paper.get("year", "n.d.")
            source = paper.get("source", "unknown")
            evidence = paper.get("evidence_level", "unknown")
            lines.append(f"{index}. {title} ({year}) - {source} [{evidence}]")

        matrix = state.get("literature_matrix", [])
        if matrix:
            lines.extend(["", "# 文献矩阵摘要", ""])
            for row in matrix:
                lines.append(
                    f"- {row.get('title', 'Untitled')}："
                    f"{row.get('role_in_survey', '未提供')}"
                )
        final_report = "\n".join(lines)

    return {
        "final_report": final_report,
        "current_step": "final_report",
        "active_agent": "final_report_node",
        "next_node": "evaluation",
    }


def evaluation_node(state: AgentState) -> AgentState:
    try:
        result = evaluate_state(state, include_llm_judge=True)
        EvaluationRepository().save(result)
        return {
            "evaluation_result": result.model_dump(),
            "evaluation_status": result.status,
            "evaluation_version": result.evaluation_version,
            "evaluation_warnings": result.warnings,
            "current_step": "evaluation",
            "active_agent": "evaluation_node",
            "next_node": "memory_write",
        }
    except Exception as exc:
        warning = f"评估模块执行失败，报告与长期记忆流程继续：{exc}"
        return {
            "evaluation_result": {},
            "evaluation_status": "error",
            "evaluation_version": EVALUATION_VERSION,
            "evaluation_warnings": [warning],
            "current_step": "evaluation_failed",
            "active_agent": "evaluation_node",
            "next_node": "memory_write",
        }


def memory_write_node(state: AgentState) -> AgentState:
    candidates = build_memory_candidates(build_memory_write_context(state))
    if not candidates:
        return {
            "memory_candidates": [],
            "current_step": "memory_write_skipped",
            "active_agent": "memory_write_node",
            "next_node": "end",
        }

    review_state = build_review_state(
        review_type="long_term_memory",
        review_message="请确认以下内容是否写入长期记忆。只有批准后才会保存。",
        review_items=candidates,
        allowed_actions=["approve", "reject"],
    )
    return {
        "memory_candidates": candidates,
        "current_step": "memory_write",
        "active_agent": "memory_write_node",
        **review_state,
    }
