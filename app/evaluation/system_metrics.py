from app.evaluation.schemas import MetricResult


def evaluate_system(state: dict) -> list[MetricResult]:
    timings = [
        item for item in state.get("node_timings", []) if isinstance(item, dict)
    ]
    valid_timings = [
        item
        for item in timings
        if _number(item.get("duration_ms")) >= 0 and item.get("node")
    ]
    total_ms = round(sum(_number(item.get("duration_ms")) for item in timings), 2)
    slowest = max(
        timings,
        key=lambda item: _number(item.get("duration_ms")),
        default=None,
    )

    tools = [
        item for item in state.get("tool_outputs", []) if isinstance(item, dict)
    ]
    successful_tools = sum(1 for item in tools if item.get("status") == "success")
    timing_score = _ratio(len(valid_timings), len(timings))
    tool_score = _ratio(successful_tools, len(tools)) if tools else 0.0
    error_free = not bool(state.get("error"))

    timing_details = [f"节点总耗时：{total_ms:.2f} ms"]
    if slowest:
        timing_details.append(
            f"最慢节点：{slowest.get('node')} "
            f"({_number(slowest.get('duration_ms')):.2f} ms)"
        )

    return [
        MetricResult(
            key="node_timing_integrity",
            label="节点耗时记录完整率",
            dimension="system",
            score=timing_score,
            weight=0.40,
            passed=bool(timings) and len(valid_timings) == len(timings),
            value=f"{len(valid_timings)}/{len(timings)}",
            target="100%",
            numerator=len(valid_timings),
            denominator=len(timings),
            details=timing_details,
        ),
        MetricResult(
            key="tool_success_rate",
            label="外部工具调用成功率",
            dimension="system",
            score=tool_score,
            weight=0.30,
            passed=bool(tools) and successful_tools == len(tools),
            value=f"{successful_tools}/{len(tools)}",
            target="100%",
            numerator=successful_tools,
            denominator=len(tools),
        ),
        MetricResult(
            key="workflow_error_free",
            label="工作流无错误完成",
            dimension="system",
            score=100.0 if error_free else 0.0,
            weight=0.30,
            passed=error_free,
            value="无错误" if error_free else str(state.get("error")),
            target="无错误",
        ),
    ]


def _ratio(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round(min(100.0, numerator / denominator * 100), 2)


def _number(value) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0
