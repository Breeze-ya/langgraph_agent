from pathlib import Path
import json

from app.evaluation.batch_runner import run_batch_evaluation
from app.evaluation.cli import main as evaluation_cli_main
from app.evaluation.comparison import compare_batch_reports
from app.evaluation.repository import EvaluationRepository
from app.evaluation.report_writer import load_batch_report, write_batch_report
from app.evaluation.runner import evaluate_state
from app.evaluation.schemas import BatchEvaluationReport, BenchmarkCase
from app.graph import nodes as nodes_module
from app.storage.sqlite_store import SQLiteStateStore


def _complete_state() -> dict:
    papers = [
        {
            "paper_id": "arxiv:1",
            "title": "Retrieval Evaluation",
            "abstract": "retrieval benchmark",
            "source": "arxiv",
            "evidence_level": "full_text",
        },
        {
            "paper_id": "arxiv:2",
            "title": "Generation Evaluation",
            "abstract": "generation metrics",
            "source": "arxiv",
            "evidence_level": "abstract_only",
        },
    ]
    report = """
# RAG 评估综述
## 1. 研究背景
背景结论 [full_text: arxiv:1]。
## 2. 文献检索与证据分级说明
检索说明 [abstract_only: arxiv:2]。
## 3. 研究方向分类
分类。
## 4. 代表性论文分析
分析。
## 5. 方法对比
对比。
## 6. 研究不足
不足。
## 7. 发展趋势
趋势。
## 8. 参考文献
- arxiv:1
- arxiv:2
"""
    return {
        "run_id": "run-eval-1",
        "research_topic": "RAG evaluation",
        "paper_candidates": papers,
        "selected_papers": papers,
        "evidence_levels": {
            "arxiv:1": "full_text",
            "arxiv:2": "abstract_only",
        },
        "parsed_papers": {"arxiv:1": "full text"},
        "evidence_cards": [
            {
                "paper_id": "arxiv:1",
                "evidence_level": "full_text",
                "page": 1,
                "snippet": "full evidence",
            },
            {
                "paper_id": "arxiv:2",
                "evidence_level": "abstract_only",
                "page": None,
                "snippet": "abstract evidence",
            },
        ],
        "literature_matrix": [
            {"paper_id": "arxiv:1", "evidence_level": "full_text"},
            {"paper_id": "arxiv:2", "evidence_level": "abstract_only"},
        ],
        "final_report": report,
        "tool_outputs": [
            {"tool_name": "arxiv_search_tool", "status": "success"},
            {"tool_name": "openalex_metadata_tool", "status": "success"},
            {"tool_name": "unpaywall_access_tool", "status": "success"},
        ],
        "node_timings": [
            {"node": "literature_search_tool", "duration_ms": 100},
            {"node": "writer_agent", "duration_ms": 200},
        ],
    }


def test_complete_state_passes_deterministic_evaluation():
    result = evaluate_state(
        _complete_state(),
        BenchmarkCase(
            case_id="rag-eval",
            research_topic="RAG evaluation",
            expected_keywords=["retrieval", "generation"],
            min_selected_papers=2,
        ),
    )

    assert result.status == "passed"
    assert result.overall_score == 100
    assert all(gate.passed for gate in result.hard_gates)
    assert result.diagnostics["slowest_node"] == "writer_agent"


def test_source_contract_violation_is_a_hard_failure():
    state = _complete_state()
    state["paper_candidates"].append(
        {"paper_id": "openalex:1", "title": "Wrong", "source": "openalex"}
    )
    state["tool_outputs"].append(
        {"tool_name": "openalex_search_tool", "status": "success"}
    )

    result = evaluate_state(state)

    assert result.status == "failed"
    assert not next(
        gate for gate in result.hard_gates if gate.key == "candidate_source_contract"
    ).passed
    assert any("硬门禁失败" in warning for warning in result.warnings)


def test_evaluation_allows_zotero_candidates_only_when_switch_is_enabled():
    state = _complete_state()
    state["use_zotero_mcp"] = True
    state["paper_candidates"] = [
        {
            "paper_id": "zotero:ABC12345",
            "title": "Local paper",
            "source": "zotero",
        },
        *state["paper_candidates"],
    ]

    result = evaluate_state(state)
    source_gate = next(
        gate for gate in result.hard_gates if gate.key == "candidate_source_contract"
    )

    assert source_gate.passed is True
    assert source_gate.label == "候选论文只能来自 Zotero 或 arXiv"


def test_invalid_report_citation_is_exposed_in_metric_details():
    state = _complete_state()
    state["final_report"] = state["final_report"].replace(
        "[full_text: arxiv:1]",
        "[full_text: unknown]",
    )

    result = evaluate_state(state)
    metric = next(item for item in result.metrics if item.key == "citation_validity")

    assert metric.passed is False
    assert metric.score == 50
    assert metric.details == ["无效引用：full_text: unknown"]


def test_evaluation_repository_round_trip(tmp_path: Path):
    repository = EvaluationRepository(tmp_path / "evaluation.db")
    result = evaluate_state(_complete_state())

    evaluation_id = repository.save(result)
    loaded = repository.load(evaluation_id)
    latest = repository.latest_for_run("run-eval-1")

    assert loaded == result
    assert latest is not None
    assert latest.evaluation_id == evaluation_id


def test_evaluation_node_persists_result_and_continues(tmp_path: Path, monkeypatch):
    repository = EvaluationRepository(tmp_path / "evaluation.db")
    monkeypatch.setattr(nodes_module, "EvaluationRepository", lambda: repository)
    monkeypatch.setenv("EVALUATION_LLM_JUDGE_ENABLED", "false")

    update = nodes_module.evaluation_node(_complete_state())

    assert update["evaluation_status"] == "passed"
    assert update["next_node"] == "memory_write"
    assert repository.latest_for_run("run-eval-1") is not None


def test_llm_judge_adds_groundedness_and_hallucination_metrics(monkeypatch):
    monkeypatch.setenv("EVALUATION_LLM_JUDGE_ENABLED", "true")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setattr(
        "app.evaluation.llm_judge.invoke_json",
        lambda **kwargs: {
            "passed": True,
            "groundedness_score": 90,
            "synthesis_score": 85,
            "coverage_score": 88,
            "hallucination_risk_score": 10,
            "unsupported_claims": [],
            "strengths": ["证据充分"],
            "recommendations": [],
        },
    )

    result = evaluate_state(_complete_state(), include_llm_judge=True)

    assert result.llm_judge is not None
    assert result.llm_judge.status == "completed"
    assert result.llm_judge.groundedness_score == 90
    assert any(metric.key == "llm_hallucination_safety" for metric in result.metrics)


def test_batch_evaluation_marks_missing_runs_and_writes_reports(tmp_path: Path):
    state_store = SQLiteStateStore(tmp_path / "state.db")
    state_store.save_run(_complete_state())
    repository = EvaluationRepository(tmp_path / "evaluation.db")
    cases = [
        BenchmarkCase(
            case_id="available",
            research_topic="RAG evaluation",
            expected_keywords=["retrieval"],
            min_selected_papers=2,
        ),
        BenchmarkCase(case_id="missing", research_topic="missing topic"),
    ]

    report = run_batch_evaluation(
        cases,
        tmp_path / "benchmark.jsonl",
        state_store,
        repository,
        evaluation_version="test-v1",
    )
    json_path, markdown_path = write_batch_report(report, tmp_path / "reports")

    assert report.evaluated_cases == 1
    assert report.missing_cases == 1
    assert report.cases[1].status == "missing_run"
    assert load_batch_report(json_path) == report
    assert "版本" in markdown_path.read_text(encoding="utf-8")


def test_batch_version_comparison_counts_regressions(tmp_path: Path):
    state_store = SQLiteStateStore(tmp_path / "state.db")
    state_store.save_run(_complete_state())
    cases = [BenchmarkCase(case_id="case-1", research_topic="RAG evaluation")]
    current = run_batch_evaluation(
        cases,
        "benchmark.jsonl",
        state_store,
        EvaluationRepository(tmp_path / "current.db"),
        evaluation_version="current",
    )
    baseline_data = current.model_dump()
    baseline_data["evaluation_version"] = "baseline"
    baseline_data["average_score"] = current.average_score + 5
    baseline_data["cases"][0]["overall_score"] = current.cases[0].overall_score + 5
    baseline = BatchEvaluationReport.model_validate(baseline_data)

    comparison = compare_batch_reports(current, baseline)

    assert comparison.score_delta == -5
    assert comparison.regressed_cases == 1


def test_evaluation_cli_generates_json_and_markdown(tmp_path: Path):
    state_store = SQLiteStateStore(tmp_path / "state.db")
    state_store.save_run(_complete_state())
    benchmark = tmp_path / "benchmark.jsonl"
    benchmark.write_text(
        json.dumps(
            {
                "case_id": "rag",
                "research_topic": "RAG evaluation",
                "expected_keywords": ["retrieval"],
                "min_selected_papers": 2,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "reports"

    exit_code = evaluation_cli_main(
        [
            "--benchmark",
            str(benchmark),
            "--workflow-db",
            str(tmp_path / "state.db"),
            "--evaluation-db",
            str(tmp_path / "evaluation.db"),
            "--output-dir",
            str(output_dir),
            "--version",
            "cli-test",
        ]
    )

    assert exit_code == 0
    assert len(list(output_dir.glob("*.json"))) == 1
    assert len(list(output_dir.glob("*.md"))) == 1
