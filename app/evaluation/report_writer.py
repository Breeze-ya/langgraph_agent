import json
import re
from datetime import datetime
from pathlib import Path

from app.evaluation.schemas import BatchEvaluationReport


def write_batch_report(
    report: BatchEvaluationReport,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    version = re.sub(r"[^a-zA-Z0-9_.-]+", "-", report.evaluation_version)
    stem = f"batch-{version}-{stamp}"
    json_path = directory / f"{stem}.json"
    markdown_path = directory / f"{stem}.md"
    json_path.write_text(
        json.dumps(report.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def load_batch_report(path: str | Path) -> BatchEvaluationReport:
    return BatchEvaluationReport.model_validate_json(
        Path(path).read_text(encoding="utf-8")
    )


def _markdown(report: BatchEvaluationReport) -> str:
    lines = [
        "# 论文综述 Agent 批量评估报告",
        "",
        f"- 评估版本：`{report.evaluation_version}`",
        f"- 生成时间：{report.created_at}",
        f"- Benchmark：`{report.benchmark_path}`",
        f"- 案例总数：{report.total_cases}",
        f"- 已评估：{report.evaluated_cases}",
        f"- 缺少本地运行：{report.missing_cases}",
        f"- 平均分：{report.average_score:.2f}",
        f"- Token 总量：{report.total_tokens}",
        f"- 估算费用：{report.total_estimated_cost:.8f} {report.currency}",
        "",
        "## 案例结果",
        "",
        "| Case | 主题 | Run ID | 状态 | 总分 | 检索 | 证据 | 综述 | 系统 | Token | 费用 |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report.cases:
        dimensions = item.dimension_scores
        lines.append(
            f"| {item.case_id} | {item.research_topic} | {item.run_id or '-'} | "
            f"{item.status} | {_score(item.overall_score)} | "
            f"{_score(dimensions.get('retrieval'))} | "
            f"{_score(dimensions.get('evidence'))} | "
            f"{_score(dimensions.get('report'))} | "
            f"{_score(dimensions.get('system'))} | {item.total_tokens} | "
            f"{item.estimated_cost:.8f} {item.currency} |"
        )

    if report.comparison:
        comparison = report.comparison
        lines.extend(
            [
                "",
                "## 版本对比",
                "",
                f"- 基线版本：`{comparison.baseline_version}`",
                f"- 当前版本：`{comparison.current_version}`",
                f"- 平均分变化：{comparison.score_delta:+.2f}",
                f"- 估算费用变化：{comparison.cost_delta:+.8f}",
                f"- 提升案例：{comparison.improved_cases}",
                f"- 回退案例：{comparison.regressed_cases}",
                f"- 持平案例：{comparison.unchanged_cases}",
            ]
        )
    return "\n".join(lines) + "\n"


def _score(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"
