import argparse
from pathlib import Path

from app.evaluation.ablation_report import write_ablation_report
from app.evaluation.ablation_runner import run_ablation_evaluation
from app.evaluation.benchmark_loader import load_benchmark_cases
from app.evaluation.repository import EvaluationRepository
from app.evaluation.runner import EVALUATION_VERSION
from app.storage.sqlite_store import DEFAULT_DB_PATH, SQLiteStateStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="比较同主题、不同真实工作流消融变体的已完成运行。"
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=Path("data/evaluation/benchmark_cases.jsonl"),
    )
    parser.add_argument("--workflow-db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--evaluation-db", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/evaluation/reports"),
    )
    parser.add_argument("--version", default=EVALUATION_VERSION)
    parser.add_argument("--llm-judge", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repository = (
        EvaluationRepository(args.evaluation_db)
        if args.evaluation_db
        else EvaluationRepository()
    )
    report = run_ablation_evaluation(
        cases=load_benchmark_cases(args.benchmark),
        benchmark_path=args.benchmark,
        state_store=SQLiteStateStore(args.workflow_db),
        repository=repository,
        evaluation_version=args.version,
        include_llm_judge=args.llm_judge,
    )
    json_path, markdown_path = write_ablation_report(report, args.output_dir)
    print("消融评估完成。只有真实保存过的变体运行才会参与比较。")
    print(f"JSON：{json_path.resolve()}")
    print(f"Markdown：{markdown_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
