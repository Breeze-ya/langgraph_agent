import json
import re
from datetime import datetime
from pathlib import Path

from app.evaluation.schemas import AblationReport


def write_ablation_report(
    report: AblationReport,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    version = re.sub(r"[^a-zA-Z0-9_.-]+", "-", report.evaluation_version)
    stem = f"ablation-{version}-{stamp}"
    json_path = directory / f"{stem}.json"
    markdown_path = directory / f"{stem}.md"
    json_path.write_text(
        json.dumps(report.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def _markdown(report: AblationReport) -> str:
    lines = [
        "# 论文综述 Agent 消融实验报告",
        "",
        f"- 评估版本：`{report.evaluation_version}`",
        f"- 生成时间：{report.created_at}",
        f"- Benchmark：`{report.benchmark_path}`",
        "",
        "## 变体汇总",
        "",
        "| 变体 | 说明 | 已评估 | 缺失 | 平均分 | 相对完整系统变化 | 平均 Token | 总费用 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report.variants:
        delta = (
            "-"
            if item.paired_delta_vs_full is None
            else f"{item.paired_delta_vs_full:+.2f}"
        )
        lines.append(
            f"| {item.variant_id} | {item.label} | {item.evaluated_cases} | "
            f"{item.missing_cases} | {item.average_score:.2f} | {delta} | "
            f"{item.average_tokens:.2f} | "
            f"{item.total_estimated_cost:.8f} {item.currency} |"
        )

    lines.extend(["", "## 配对案例明细", ""])
    for variant in report.variants:
        lines.extend(
            [
                f"### {variant.label} (`{variant.variant_id}`)",
                "",
                "| Case | 状态 | 总分 | Run ID |",
                "|---|---|---:|---|",
            ]
        )
        for item in variant.cases:
            score = "-" if item.overall_score is None else f"{item.overall_score:.2f}"
            lines.append(
                f"| {item.case_id} | {item.status} | {score} | {item.run_id or '-'} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"
