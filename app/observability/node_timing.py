from collections import defaultdict
from datetime import datetime
from time import perf_counter
from typing import Callable

from app.graph.state import AgentState
from app.llm.usage import finish_usage_capture, start_usage_capture
from app.memory.short_term import merge_short_term_memory
from app.utils.logger import get_logger


LOGGER = get_logger("workflow.node_timing")


def execute_node_with_timing(
    node_name: str,
    node_func: Callable[[AgentState], AgentState],
    state: AgentState,
) -> AgentState:
    """执行节点、合并状态并追加一次可持久化的耗时记录。"""
    started_at = _now_iso()
    started = perf_counter()
    usage_tokens = start_usage_capture(
        node=node_name,
        run_id=str(state.get("run_id") or ""),
    )
    try:
        result = node_func(state)
    except Exception:
        finish_usage_capture(usage_tokens)
        duration_ms = _duration_ms(started)
        LOGGER.exception(
            "节点执行失败 | run_id=%s | node=%s | duration_ms=%.2f",
            state.get("run_id", "-"),
            node_name,
            duration_ms,
        )
        raise

    duration_ms = _duration_ms(started)
    usage_events = finish_usage_capture(usage_tokens)
    merged_state = merge_short_term_memory(state, result)
    merged_state["llm_usage"] = [
        *[dict(item) for item in state.get("llm_usage", [])],
        *usage_events,
    ]
    timing = _timing_record(node_name, state, merged_state, started_at, duration_ms)
    timings = [dict(item) for item in state.get("node_timings", [])]
    timings.append(timing)
    merged_state["node_timings"] = timings

    LOGGER.info(
        "节点执行完成 | run_id=%s | seq=%s | node=%s | duration_ms=%.2f | step=%s | next=%s",
        timing["run_id"],
        timing["sequence"],
        node_name,
        duration_ms,
        timing["current_step"],
        timing["next_node"],
    )
    return merged_state


def summarize_node_timings(timings: list[dict] | None) -> dict:
    """生成前端需要的总耗时、最慢节点和按节点聚合统计。"""
    records = [dict(item) for item in (timings or [])]
    total_ms = sum(_number(item.get("duration_ms")) for item in records)
    slowest = max(records, key=lambda item: _number(item.get("duration_ms")), default=None)
    grouped: dict[str, list[float]] = defaultdict(list)
    for item in records:
        grouped[str(item.get("node") or "unknown")].append(
            _number(item.get("duration_ms"))
        )
    by_node = [
        {
            "node": node,
            "calls": len(durations),
            "total_ms": round(sum(durations), 2),
            "average_ms": round(sum(durations) / len(durations), 2),
            "max_ms": round(max(durations), 2),
        }
        for node, durations in grouped.items()
    ]
    by_node.sort(key=lambda item: item["total_ms"], reverse=True)
    return {
        "execution_count": len(records),
        "total_ms": round(total_ms, 2),
        "slowest": slowest,
        "by_node": by_node,
    }


def format_duration(duration_ms: float | int | None) -> str:
    value = _number(duration_ms)
    if value < 1:
        return f"{value:.2f} ms"
    if value < 1000:
        return f"{value:.1f} ms"
    if value < 60_000:
        return f"{value / 1000:.2f} s"
    minutes = int(value // 60_000)
    seconds = (value % 60_000) / 1000
    return f"{minutes} min {seconds:.1f} s"


def timing_table_rows(timings: list[dict] | None) -> list[dict]:
    return [
        {
            "序号": item.get("sequence"),
            "节点": item.get("node"),
            "执行阶段": item.get("current_step"),
            "开始时间": item.get("started_at"),
            "结束时间": item.get("finished_at"),
            "耗时": format_duration(item.get("duration_ms")),
            "耗时毫秒": _number(item.get("duration_ms")),
            "状态": item.get("status", "success"),
        }
        for item in (timings or [])
    ]


def _timing_record(
    node_name: str,
    previous_state: AgentState,
    merged_state: AgentState,
    started_at: str,
    duration_ms: float,
) -> dict:
    return {
        "sequence": len(previous_state.get("node_timings", [])) + 1,
        "run_id": previous_state.get("run_id", ""),
        "node": node_name,
        "active_agent": merged_state.get("active_agent", ""),
        "current_step": merged_state.get("current_step", ""),
        "next_node": merged_state.get("next_node", ""),
        "started_at": started_at,
        "finished_at": _now_iso(),
        "duration_ms": duration_ms,
        "status": "success",
    }


def _duration_ms(started: float) -> float:
    return round((perf_counter() - started) * 1000, 2)


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _number(value) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0
