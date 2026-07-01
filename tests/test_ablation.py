from pathlib import Path

from app.evaluation.ablation_config import get_ablation_config
from app.evaluation.ablation_report import write_ablation_report
from app.evaluation.ablation_runner import run_ablation_evaluation
from app.evaluation.repository import EvaluationRepository
from app.evaluation.schemas import BenchmarkCase
from app.graph import nodes
from app.graph import workflow as workflow_module
from app.storage.sqlite_store import SQLiteStateStore
from app.tools.schemas import ToolResult


def _paper() -> dict:
    return {
        "paper_id": "arxiv:1",
        "title": "RAG Evaluation",
        "authors": [],
        "year": 2025,
        "abstract": "retrieval generation evaluation",
        "doi": None,
        "arxiv_id": "1",
        "source": "arxiv",
        "url": "https://arxiv.org/abs/1",
        "pdf_url": "https://arxiv.org/pdf/1",
        "pdf_urls": ["https://arxiv.org/pdf/1"],
        "citation_count": 0,
        "fulltext_available": False,
        "evidence_level": "abstract_only",
    }


def _saved_state(run_id: str, variant: str) -> dict:
    paper = _paper()
    return {
        "run_id": run_id,
        "research_topic": "RAG evaluation",
        "ablation_variant": variant,
        "ablation_config": get_ablation_config(variant).model_dump(),
        "paper_candidates": [paper],
        "selected_papers": [paper],
        "evidence_levels": {"arxiv:1": "abstract_only"},
        "evidence_cards": [
            {
                "paper_id": "arxiv:1",
                "evidence_level": "abstract_only",
                "snippet": "retrieval evidence",
            }
        ],
        "literature_matrix": [
            {"paper_id": "arxiv:1", "evidence_level": "abstract_only"}
        ],
        "final_report": (
            "研究背景 文献检索与证据分级说明 研究方向分类 代表性论文分析 "
            "方法对比 研究不足 发展趋势 参考文献 "
            "[abstract_only: arxiv:1]"
        ),
        "tool_outputs": [{"tool_name": "arxiv_search_tool", "status": "success"}],
        "node_timings": [{"node": "writer_agent", "duration_ms": 10}],
    }


def test_without_memory_variant_skips_memory_lookup(monkeypatch):
    monkeypatch.setattr(
        nodes,
        "search_long_term_memory",
        lambda topic: (_ for _ in ()).throw(AssertionError("不应读取长期记忆")),
    )

    result = nodes.memory_read_node(_saved_state("run", "without_memory"))

    assert result["current_step"] == "memory_read_skipped"
    assert result["memory_context"] == ""


def test_run_workflow_persists_selected_ablation_variant(monkeypatch):
    captured = {}

    class FakeWorkflow:
        def invoke(self, state):
            captured.update(state)
            return {**state, "current_step": "test"}

    class FakeStore:
        def save_run(self, state):
            return state["run_id"]

    monkeypatch.setattr(workflow_module, "build_workflow", lambda: FakeWorkflow())
    monkeypatch.setattr(workflow_module, "SQLiteStateStore", FakeStore)

    result = workflow_module.run_workflow(
        "RAG evaluation",
        ablation_variant="without_critic",
    )

    assert captured["ablation_variant"] == "without_critic"
    assert captured["ablation_config"]["use_critic"] is False
    assert result["ablation_variant"] == "without_critic"


def test_without_openalex_metadata_never_calls_metadata_tool(monkeypatch):
    def fake_arxiv(queries, max_results):
        return ToolResult(
            tool_name="arxiv_search_tool",
            status="success",
            result=[_paper()],
        )

    monkeypatch.setattr(nodes, "search_arxiv_queries", fake_arxiv)
    monkeypatch.setattr(
        nodes,
        "lookup_openalex_metadata",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("不应调用 OpenAlex")
        ),
    )
    result = nodes.literature_search_node(
        {
            "research_topic": "RAG evaluation",
            "search_queries": ["RAG evaluation"],
            "ablation_variant": "without_openalex_metadata",
            "ablation_config": get_ablation_config(
                "without_openalex_metadata"
            ).model_dump(),
        }
    )

    assert result["paper_candidates"][0]["source"] == "arxiv"
    assert all(
        output.get("tool_name") != "openalex_metadata_tool"
        for output in result["tool_outputs"]
    )


def test_abstract_only_variant_skips_remote_fulltext(monkeypatch):
    monkeypatch.setattr(
        nodes,
        "attach_remote_fulltexts",
        lambda state: (_ for _ in ()).throw(AssertionError("不应获取全文")),
    )
    monkeypatch.setattr(
        nodes,
        "reading_agent_node",
        lambda state: {
            "reading_notes": [],
            "current_step": "reading",
            "next_node": "literature_matrix",
        },
    )
    state = _saved_state("run", "abstract_only")
    state["selected_papers"][0]["evidence_level"] = "full_text"
    state["evidence_levels"] = {"arxiv:1": "full_text"}

    result = nodes.reading_node(state)

    assert result["evidence_levels"]["arxiv:1"] == "abstract_only"
    assert result["parsed_papers"] == {}


def test_without_critic_variant_routes_directly_to_final_report():
    result = nodes.critic_node(_saved_state("run", "without_critic"))

    assert result["critic_mode"] == "ablation_skipped"
    assert result["next_node"] == "final_report"


def test_ablation_runner_only_compares_real_saved_variants(tmp_path: Path):
    state_store = SQLiteStateStore(tmp_path / "state.db")
    state_store.save_run(_saved_state("full-run", "full"))
    state_store.save_run(_saved_state("memory-run", "without_memory"))
    report = run_ablation_evaluation(
        [BenchmarkCase(case_id="rag", research_topic="RAG evaluation")],
        "benchmark.jsonl",
        state_store,
        EvaluationRepository(tmp_path / "evaluation.db"),
        evaluation_version="ablation-test",
    )
    json_path, markdown_path = write_ablation_report(report, tmp_path / "reports")

    full = next(item for item in report.variants if item.variant_id == "full")
    without_memory = next(
        item for item in report.variants if item.variant_id == "without_memory"
    )
    abstract_only = next(
        item for item in report.variants if item.variant_id == "abstract_only"
    )
    assert full.evaluated_cases == 1
    assert without_memory.evaluated_cases == 1
    assert without_memory.paired_delta_vs_full == 0
    assert abstract_only.missing_cases == 1
    assert json_path.exists()
    assert "消融实验报告" in markdown_path.read_text(encoding="utf-8")
