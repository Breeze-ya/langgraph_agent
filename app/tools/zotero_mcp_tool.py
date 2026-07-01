from app.graph.state import AgentState
from app.integrations.zotero_mcp import fetch_zotero_fulltexts, search_zotero_library
from app.tools.pdf_parse_tool import parse_pdf_text
from app.tools.schemas import ToolResult


def search_zotero_queries(
    queries: list[str],
    max_results: int = 20,
) -> ToolResult:
    return search_zotero_library(queries, max_results=max_results)


def attach_zotero_fulltexts(state: AgentState) -> AgentState:
    selected_papers = [dict(paper) for paper in state.get("selected_papers", [])]
    parsed_papers = dict(state.get("parsed_papers", {}))
    parsed_pages = dict(state.get("parsed_paper_pages", {}))
    evidence_levels = dict(state.get("evidence_levels", {}))
    pending_papers = [
        paper
        for paper in selected_papers
        if paper.get("source") == "zotero"
        and str(paper.get("paper_id") or "") not in parsed_papers
    ]
    result = fetch_zotero_fulltexts(pending_papers)
    tool_outputs = list(state.get("tool_outputs", []))
    tool_outputs.append(_tool_result_summary(result))
    warnings = list(state.get("reading_warnings", []))

    if result.status == "failed":
        warnings.append(result.error or "Zotero MCP 全文读取失败。")
        return {
            "selected_papers": selected_papers,
            "parsed_papers": parsed_papers,
            "parsed_paper_pages": parsed_pages,
            "evidence_levels": evidence_levels,
            "reading_warnings": warnings,
            "tool_outputs": tool_outputs,
            "tool_results": tool_outputs,
        }

    documents = result.result if isinstance(result.result, dict) else {}
    updated_papers = []
    for paper in selected_papers:
        paper_id = str(paper.get("paper_id") or "")
        document = documents.get(paper_id) if isinstance(documents.get(paper_id), dict) else {}
        local_pdf_path = document.get("local_pdf_path")
        fulltext = document.get("fulltext")
        pages = []
        if local_pdf_path:
            parse_result = parse_pdf_text(local_pdf_path, paper_id=paper_id)
            if parse_result.status == "success":
                fulltext = parse_result.result.get("text", "")
                pages = parse_result.result.get("pages", [])
            else:
                warnings.append(
                    parse_result.error or f"{paper_id}: Zotero 本地 PDF 解析失败"
                )
        if fulltext:
            parsed_papers[paper_id] = fulltext
            parsed_pages[paper_id] = pages
            evidence_levels[paper_id] = "full_text"
            paper = {
                **paper,
                "local_pdf_path": local_pdf_path or paper.get("local_pdf_path"),
                "fulltext_available": True,
                "evidence_level": "full_text",
            }
        updated_papers.append(paper)

    warnings.extend(result.metadata.get("errors", []))
    return {
        "selected_papers": updated_papers,
        "parsed_papers": parsed_papers,
        "parsed_paper_pages": parsed_pages,
        "evidence_levels": evidence_levels,
        "reading_warnings": warnings,
        "tool_outputs": tool_outputs,
        "tool_results": tool_outputs,
    }


def _tool_result_summary(result: ToolResult) -> dict:
    count = len(result.result) if isinstance(result.result, (list, dict)) else 0
    return {
        "tool_name": result.tool_name,
        "status": result.status,
        "error": result.error,
        "metadata": {**result.metadata, "result_count": count},
    }
