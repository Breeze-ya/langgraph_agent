import argparse
from pathlib import Path

from app.evaluation.batch_runner import run_batch_evaluation
from app.evaluation.benchmark_loader import load_benchmark_cases
from app.evaluation.comparison import compare_batch_reports
from app.evaluation.repository import EvaluationRepository
from app.evaluation.report_writer import load_batch_report, write_batch_report
from app.evaluation.runner import EVALUATION_VERSION
from app.storage.sqlite_store import DEFAULT_DB_PATH, SQLiteStateStore


DEFAULT_BENCHMARK = Path("data/evaluation/benchmark_cases.jsonl")
DEFAULT_OUTPUT_DIR = Path("data/evaluation/reports")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="读取本地已完成 workflow run，执行确定性批量评估。"
    )
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--workflow-db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--evaluation-db", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--version", default=EVALUATION_VERSION)
    parser.add_argument(
        "--llm-judge",
        action="store_true",
        help="对有完整证据卡的报告额外执行 LLM Judge。",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        help="可选：上一版批量评估 JSON，用于生成版本对比。",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cases = load_benchmark_cases(args.benchmark)
    repository = (
        EvaluationRepository(args.evaluation_db)
        if args.evaluation_db
        else EvaluationRepository()
    )
    report = run_batch_evaluation(
        cases=cases,
        benchmark_path=args.benchmark,
        state_store=SQLiteStateStore(args.workflow_db),
        repository=repository,
        evaluation_version=args.version,
        include_llm_judge=args.llm_judge,
    )
    if args.baseline:
        baseline = load_batch_report(args.baseline)
        report.comparison = compare_batch_reports(report, baseline)

    json_path, markdown_path = write_batch_report(report, args.output_dir)
    print(f"批量评估完成：{report.evaluated_cases}/{report.total_cases} 个案例有完整运行。")
    print(f"JSON：{json_path.resolve()}")
    print(f"Markdown：{markdown_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
