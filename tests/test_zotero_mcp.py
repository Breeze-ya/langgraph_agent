import threading

from app.graph import workflow as workflow_module
from app.graph.nodes import deterministic_processing_node, literature_search_node
from app.integrations.zotero_mcp.parsers import (
    extract_fulltext,
    extract_item_keys,
    metadata_to_paper,
    parse_attachment_paths,
    parse_search_papers,
)
from app.integrations.zotero_mcp import client as zotero_client
from app.tools.schemas import ToolResult
from app.tools.zotero_mcp_tool import attach_zotero_fulltexts


def _paper(paper_id: str, source: str, title: str) -> dict:
    return {
        "paper_id": paper_id,
        "title": title,
        "authors": ["Test Author"],
        "year": 2025,
        "abstract": "retrieval augmented generation evaluation",
        "source": source,
        "local_library": source == "zotero",
        "zotero_item_key": "ABC12345" if source == "zotero" else None,
    }


def test_mcp_parsers_extract_keys_metadata_and_fulltext():
    search_result = [
        {
            "type": "text",
            "text": "## 1. Paper\n**Item Key:** ABC12345\n\n## 2. Paper\n**Item Key:** XYZ98765",
        }
    ]
    assert extract_item_keys(search_result) == ["ABC12345", "XYZ98765"]

    paper = metadata_to_paper(
        {
            "data": {
                "key": "ABC12345",
                "itemType": "journalArticle",
                "title": "Local RAG Evaluation",
                "abstractNote": "A local abstract.",
                "date": "2025-06-01",
                "DOI": "https://doi.org/10.1000/test",
                "creators": [{"firstName": "Ada", "lastName": "Lovelace"}],
                "citationKey": "lovelaceLocal2025",
            }
        }
    )

    assert paper is not None
    assert paper.paper_id == "zotero:ABC12345"
    assert paper.authors == ["Ada Lovelace"]
    assert paper.doi == "10.1000/test"
    assert paper.local_library is True
    assert extract_fulltext([{"type": "text", "text": "Header\n## Full Text\nBody"}]) == "Body"


def test_search_parser_skips_zotero_child_items():
    content = [
        {
            "type": "text",
            "text": (
                "## 1. Paper\n**Type:** journalArticle\n**Item Key:** ABC12345\n\n"
                "## 2. Untitled\n**Type:** note\n**Item Key:** NOTE1234"
            ),
        }
    ]

    assert extract_item_keys(content) == ["ABC12345"]


def test_search_result_is_mapped_without_per_item_metadata_call():
    response = {
        "content": [
            {
                "type": "text",
                "text": (
                    "# Search Results\n\n"
                    "## 1. Local RAG Evaluation\n"
                    "**Type:** journalArticle\n"
                    "**Item Key:** ABC12345\n"
                    "**Date:** 2025-06-01\n"
                    "**Authors:** Lovelace, Ada; Turing, Alan\n"
                    "**Abstract:** Local evidence for RAG evaluation.\n"
                    "**Tags:** `RAG`"
                ),
            }
        ]
    }

    papers = parse_search_papers(response)

    assert len(papers) == 1
    assert papers[0].paper_id == "zotero:ABC12345"
    assert papers[0].authors == ["Lovelace, Ada", "Turing, Alan"]
    assert papers[0].year == 2025
    assert papers[0].abstract == "Local evidence for RAG evaluation."


def test_attachment_path_parser_prefers_real_local_records():
    response = {
        "content": [
            {
                "type": "text",
                "text": (
                    "# Attachments\n\n"
                    "## `HTML0001` (text/html)\n"
                    "- Local path: `C:\\Zotero\\paper.html`\n\n"
                    "## `PDF00001` (application/pdf)\n"
                    "- Local path: `C:\\Zotero\\paper.pdf`"
                ),
            }
        ]
    }

    paths = parse_attachment_paths(response)

    assert paths[-1] == {
        "attachment_key": "PDF00001",
        "content_type": "application/pdf",
        "path": "C:\\Zotero\\paper.pdf",
    }


def test_search_stops_after_first_hit_and_uses_short_cache(monkeypatch):
    zotero_client.SEARCH_CACHE.clear()
    calls = []

    class FakeRuntime:
        def call_tool(self, name, arguments):
            calls.append((name, arguments))
            return {
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## 1. Local RAG\n"
                            "**Type:** journalArticle\n"
                            "**Item Key:** ABC12345\n"
                            "**Date:** 2025\n"
                            "**Authors:** Ada\n"
                            "**Abstract:** RAG evaluation"
                        ),
                    }
                ]
            }

    monkeypatch.setattr(zotero_client, "get_zotero_mcp_runtime", lambda: FakeRuntime())

    first = zotero_client.search_zotero_library(["RAG", "evaluation"], 5)
    second = zotero_client.search_zotero_library(["RAG", "evaluation"], 5)

    assert first.status == "success"
    assert len(calls) == 1
    assert calls[0][0] == "zotero_search_items"
    assert second.metadata["cache_hit"] is True


def test_disabled_switch_only_uses_arxiv(monkeypatch):
    monkeypatch.setattr(
        "app.graph.nodes.search_zotero_queries",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("不应调用 Zotero")),
    )
    monkeypatch.setattr(
        "app.graph.nodes.run_search_all_sources",
        lambda *args, **kwargs: {
            "results": [_paper("arxiv:1", "arxiv", "Arxiv RAG")],
            "errors": [],
            "tool_results": [{"tool_name": "arxiv_search_tool", "status": "success"}],
        },
    )

    result = literature_search_node(
        {
            "research_topic": "RAG evaluation",
            "search_queries": ["RAG evaluation"],
            "use_zotero_mcp": False,
        }
    )

    assert [paper["source"] for paper in result["paper_candidates"]] == ["arxiv"]


def test_enabled_switch_searches_zotero_before_arxiv(monkeypatch):
    calls = []
    both_started = threading.Barrier(2)

    def fake_zotero(*args, **kwargs):
        calls.append("zotero")
        both_started.wait(timeout=3)
        return ToolResult(
            tool_name="zotero_mcp_search_tool",
            status="success",
            result=[_paper("zotero:ABC12345", "zotero", "Local RAG")],
        )

    def fake_arxiv(*args, **kwargs):
        calls.append("arxiv")
        both_started.wait(timeout=3)
        return {
            "results": [_paper("arxiv:1", "arxiv", "Arxiv RAG")],
            "errors": [],
            "tool_results": [{"tool_name": "arxiv_search_tool", "status": "success"}],
        }

    monkeypatch.setattr("app.graph.nodes.search_zotero_queries", fake_zotero)
    monkeypatch.setattr("app.graph.nodes.run_search_all_sources", fake_arxiv)

    result = literature_search_node(
        {
            "research_topic": "RAG evaluation",
            "search_queries": ["RAG evaluation"],
            "use_zotero_mcp": True,
        }
    )

    assert set(calls) == {"zotero", "arxiv"}
    assert [paper["source"] for paper in result["paper_candidates"]] == [
        "zotero",
        "arxiv",
    ]
    assert result["tool_outputs"][0]["tool_name"] == "zotero_mcp_search_tool"


def test_zotero_failure_falls_back_to_arxiv(monkeypatch):
    monkeypatch.setattr(
        "app.graph.nodes.search_zotero_queries",
        lambda *args, **kwargs: ToolResult(
            tool_name="zotero_mcp_search_tool",
            status="failed",
            result=[],
            error="Zotero 未运行",
        ),
    )
    monkeypatch.setattr(
        "app.graph.nodes.run_search_all_sources",
        lambda *args, **kwargs: {
            "results": [_paper("arxiv:1", "arxiv", "Arxiv RAG")],
            "errors": [],
            "tool_results": [{"tool_name": "arxiv_search_tool", "status": "success"}],
        },
    )

    result = literature_search_node(
        {
            "research_topic": "RAG evaluation",
            "search_queries": ["RAG evaluation"],
            "use_zotero_mcp": True,
        }
    )

    assert result["paper_candidates"][0]["source"] == "arxiv"
    assert result["search_warnings"] == ["Zotero 未运行"]


def test_local_library_is_ranked_before_arxiv():
    result = deterministic_processing_node(
        {
            "search_queries": ["RAG evaluation"],
            "paper_candidates": [
                _paper("arxiv:1", "arxiv", "RAG Evaluation Benchmark"),
                _paper("zotero:ABC12345", "zotero", "Local Notes on RAG"),
            ],
        }
    )

    assert result["ranked_papers"][0]["source"] == "zotero"


def test_selected_zotero_fulltext_enters_existing_evidence_state(monkeypatch):
    monkeypatch.setattr(
        "app.tools.zotero_mcp_tool.fetch_zotero_fulltexts",
        lambda papers: ToolResult(
            tool_name="zotero_mcp_fulltext_tool",
            status="success",
            result={
                "zotero:ABC12345": {
                    "local_pdf_path": None,
                    "fulltext": "Local full text",
                }
            },
            metadata={"loaded": 1, "errors": []},
        ),
    )

    result = attach_zotero_fulltexts(
        {"selected_papers": [_paper("zotero:ABC12345", "zotero", "Local RAG")]}
    )

    assert result["parsed_papers"]["zotero:ABC12345"] == "Local full text"
    assert result["evidence_levels"]["zotero:ABC12345"] == "full_text"
    assert result["selected_papers"][0]["fulltext_available"] is True


def test_downloaded_zotero_pdf_uses_local_parser_with_pages(monkeypatch):
    monkeypatch.setattr(
        "app.tools.zotero_mcp_tool.fetch_zotero_fulltexts",
        lambda papers: ToolResult(
            tool_name="zotero_mcp_fulltext_tool",
            status="success",
            result={
                "zotero:ABC12345": {
                    "local_pdf_path": "C:\\Zotero\\paper.pdf",
                    "fulltext": None,
                }
            },
            metadata={"loaded": 1, "errors": [], "local_pdf_count": 1},
        ),
    )
    monkeypatch.setattr(
        "app.tools.zotero_mcp_tool.parse_pdf_text",
        lambda path, paper_id: ToolResult(
            tool_name="pdf_parse_tool",
            status="success",
            result={
                "text": "Page one\n\nPage two",
                "pages": [
                    {"page": 1, "text": "Page one"},
                    {"page": 2, "text": "Page two"},
                ],
            },
            metadata={"sqlite_cache_hit": False},
        ),
    )

    result = attach_zotero_fulltexts(
        {"selected_papers": [_paper("zotero:ABC12345", "zotero", "Local RAG")]}
    )

    assert result["parsed_paper_pages"]["zotero:ABC12345"][1]["page"] == 2
    assert result["selected_papers"][0]["local_pdf_path"] == "C:\\Zotero\\paper.pdf"


def test_run_workflow_persists_zotero_switch(monkeypatch):
    captured = {}

    class FakeWorkflow:
        def invoke(self, state):
            captured.update(state)
            return state

    monkeypatch.setattr(workflow_module, "build_workflow", lambda: FakeWorkflow())
    monkeypatch.setattr(
        workflow_module.SQLiteStateStore,
        "save_run",
        lambda self, state: state["run_id"],
    )

    result = workflow_module.run_workflow("RAG", use_zotero_mcp=True)

    assert captured["use_zotero_mcp"] is True
    assert result["use_zotero_mcp"] is True
