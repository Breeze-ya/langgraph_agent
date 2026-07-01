import json
from pathlib import Path

from app.evaluation.schemas import BenchmarkCase


def load_benchmark_cases(path: str | Path) -> list[BenchmarkCase]:
    benchmark_path = Path(path)
    cases: list[BenchmarkCase] = []
    for line_number, raw_line in enumerate(
        benchmark_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            cases.append(BenchmarkCase.model_validate(json.loads(line)))
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(
                f"Benchmark 第 {line_number} 行格式无效：{exc}"
            ) from exc
    if not cases:
        raise ValueError("Benchmark 文件中没有有效案例。")
    return cases
