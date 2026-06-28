from pathlib import Path

from app.agents.critic_agent import critic_agent_node
from app.agents.query_planner_agent import query_planner_agent_node
from app.agents.reading_agent import reading_agent_node
from app.agents.supervisor_agent import supervisor_agent_node
from app.agents.writer_agent import writer_agent_node
from app.graph.state import AgentState
from app.hitl.review import apply_config_action, apply_human_action, build_review_state
from app.literature.evidence import apply_evidence_grading
from app.literature.matrix import build_literature_matrix
from app.tools.arxiv_search_tool import search_arxiv
from app.tools.openalex_search_tool import search_openalex
from app.tools.paper_dedup_tool import dedup_papers
from app.tools.paper_rank_tool import rank_papers
from app.tools.pdf_parse_tool import parse_pdf_text
from app.tools.remote_fulltext_tool import attach_remote_fulltexts
from app.tools.schemas import Paper, ToolResult
from app.tools.tool_router import route_tools
from app.tools.unpaywall_tool import find_unpaywall_fulltext


def input_node(state: AgentState) -> AgentState:
    topic = state.get("research_topic", "").strip()
    return {
        "research_topic": topic,
        "messages": state.get("messages", [])
        + [{"role": "user", "content": topic}],
        "current_step": "input_received",
        "active_agent": "input_node",
        "next_node": "supervisor_agent",
    }


def supervisor_node(state: AgentState) -> AgentState:
    return supervisor_agent_node(state)


def query_planner_node(state: AgentState) -> AgentState:
    return query_planner_agent_node(state)


def tool_router_node(state: AgentState) -> AgentState:
    return route_tools(state)


def literature_search_node(state: AgentState) -> AgentState:
    queries = [query for query in state.get("search_queries", []) if query]
    fallback_queries = [
        query
        for query in [
            state.get("research_topic"),
            "retrieval augmented generation evaluation",
        ]
        if query and query not in queries
    ]
    next_tools = state.get("next_tools") or ["arxiv_search_tool"]
    max_papers = state.get("max_papers", 20)
    per_query = max(1, min(3, max_papers // max(len(queries), 1) + 1))
    papers: list[dict] = []
    tool_outputs: list[dict] = []

    for tool_name in next_tools:
        if tool_name not in {"arxiv_search_tool", "openalex_search_tool"}:
            continue
        for query in queries:
            result = _run_search_tool(tool_name, query, per_query)
            tool_outputs.append(
                {
                    "tool_name": result.tool_name,
                    "status": result.status,
                    "error": result.error,
                    "metadata": result.metadata,
                }
            )
            if result.status == "failed":
                if result.metadata.get("error_type") == "config_required":
                    return _config_required_from_tool(result)
                continue
            papers.extend(result.result)

    if not papers and fallback_queries:
        for query in fallback_queries:
            result = search_arxiv(query, max_results=3)
            tool_outputs.append(
                {
                    "tool_name": result.tool_name,
                    "status": result.status,
                    "error": result.error,
                    "metadata": {**result.metadata, "fallback": True},
                }
            )
            if result.status == "success":
                papers.extend(result.result)
                if papers:
                    break

    if not papers:
        return {
            "tool_outputs": tool_outputs,
            "paper_candidates": [],
            "current_step": "literature_search_failed",
            "active_agent": "literature_search_tool",
            "next_node": "final_report",
            "error": "真实论文检索未返回结果，请检查检索式、网络或工具配置。",
        }

    enriched_papers, unpaywall_outputs, config_required = _enrich_papers_with_unpaywall(
        papers
    )
    tool_outputs.extend(unpaywall_outputs)
    if config_required:
        return _config_required_from_tool(config_required)

    return {
        "paper_candidates": enriched_papers,
        "tool_outputs": tool_outputs,
        "current_step": "literature_search",
        "active_agent": "literature_search_tool",
        "next_node": "deterministic_processing",
    }


def _run_search_tool(tool_name: str, query: str, max_results: int) -> ToolResult:
    if tool_name == "openalex_search_tool":
        return search_openalex(query, max_results=max_results)
    return search_arxiv(query, max_results=max_results)


def _enrich_papers_with_unpaywall(
    papers: list[dict],
) -> tuple[list[dict], list[dict], ToolResult | None]:
    enriched = []
    tool_outputs = []
    for paper in papers:
        if not _needs_unpaywall_lookup(paper):
            enriched.append(paper)
            continue

        result = find_unpaywall_fulltext(paper["doi"])
        tool_outputs.append(
            {
                "tool_name": result.tool_name,
                "status": result.status,
                "error": result.error,
                "metadata": result.metadata,
            }
        )
        if result.status == "failed":
            if result.metadata.get("error_type") == "config_required":
                return papers, tool_outputs, result
            enriched.append(paper)
            continue

        enriched.append(_apply_unpaywall_result(paper, result.result))
    return enriched, tool_outputs, None


def _needs_unpaywall_lookup(paper: dict) -> bool:
    return bool(paper.get("doi") and not paper.get("pdf_url"))


def _apply_unpaywall_result(paper: dict, result: dict) -> dict:
    pdf_url = result.get("pdf_url")
    if not pdf_url:
        return {
            **paper,
            "oa_landing_page_url": result.get("landing_page_url"),
            "is_oa": result.get("is_oa", False),
        }
    return {
        **paper,
        "pdf_url": pdf_url,
        "oa_landing_page_url": result.get("landing_page_url"),
        "is_oa": result.get("is_oa", False),
        "fulltext_available": True,
        "evidence_level": "full_text",
    }


def _config_required_from_tool(result: ToolResult) -> AgentState:
    missing = result.metadata.get("missing_env_vars", [])
    return {
        "current_step": "config_required",
        "active_agent": result.tool_name,
        "next_node": "human_config_review",
        "requires_user_action": True,
        "config_required": True,
        "missing_api_keys": missing,
        "config_message": (
            f"{result.tool_name} 缺少必要配置：{', '.join(missing)}。"
            "请在 .env 或系统环境变量中配置后继续。"
        ),
        "resume_node": "literature_search_tool",
        "tool_outputs": [
            {
                "tool_name": result.tool_name,
                "status": result.status,
                "error": result.error,
                "metadata": result.metadata,
            }
        ],
    }


def human_config_review_node(state: AgentState) -> AgentState:
    return apply_config_action(state)


def deterministic_processing_node(state: AgentState) -> AgentState:
    valid_papers = []
    for paper in state.get("paper_candidates", []):
        try:
            valid_papers.append(Paper(**paper))
        except Exception:
            continue

    deduped = dedup_papers(valid_papers)
    ranked = rank_papers(
        deduped,
        query=" ".join(state.get("search_queries", [])),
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
    fulltext_state = attach_remote_fulltexts(state)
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
    return {
        **fulltext_state,
        **reading_agent_node({**state, **fulltext_state}),
    }


def literature_matrix_node(state: AgentState) -> AgentState:
    matrix_state = build_literature_matrix(state)
    review_state = build_review_state(
        review_type="literature_matrix",
        review_message="请确认文献矩阵是否用于生成综述大纲和正文。",
        review_items=matrix_state.get("literature_matrix", []),
    )
    return {**matrix_state, **review_state}


def writer_node(state: AgentState) -> AgentState:
    draft_state = writer_agent_node(state)
    if draft_state.get("draft_outline"):
        review_state = build_review_state(
            review_type="draft_outline",
            review_message="请确认综述大纲是否进入 Critic 校验。",
            review_items=[draft_state["draft_outline"]],
        )
        return {**draft_state, **review_state}
    return draft_state


def critic_node(state: AgentState) -> AgentState:
    return critic_agent_node(state)


def human_review_node(state: AgentState) -> AgentState:
    return apply_human_action(state)


def pdf_parse_node(state: AgentState) -> AgentState:
    parsed_papers = dict(state.get("parsed_papers", {}))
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
        result = parse_pdf_text(pdf_path)
        if result.status == "success":
            parsed_papers[paper_id] = result.result.get("text", "")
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
        "next_node": "end",
    }
