import re


def build_task_statistics(state: dict, evaluation_result: dict) -> list[dict[str, str]]:
    """将评估结果转换为面向用户的本次任务统计。"""
    candidates = _dict_items(state.get("paper_candidates"))
    selected = _dict_items(state.get("selected_papers"))
    deduplicated_count = _deduplicated_count(state, candidates)
    fulltext_count = _fulltext_count(state, selected)
    cache_rate = _cache_hit_rate(state)
    compression_rate = _compression_reduction(state)
    citation_coverage = _metric_percentage(
        evaluation_result,
        "matrix_citation_coverage",
    )

    return [
        _row("本次任务共检索论文", _count(len(candidates))),
        _row("去重后", _count(deduplicated_count)),
        _row("筛选核心论文", _count(len(selected))),
        _row("全文可用论文", _count(fulltext_count)),
        _row("缓存命中率", _percentage(cache_rate)),
        _row(
            "上下文压缩减少",
            f"约 {_percentage(compression_rate)} Token"
            if compression_rate is not None
            else "暂无数据",
        ),
        _row("最终报告引用覆盖率", _percentage(citation_coverage)),
    ]


def _deduplicated_count(state: dict, candidates: list[dict]) -> int:
    if isinstance(state.get("ranked_papers"), list):
        return len(_dict_items(state.get("ranked_papers")))
    keys = {_paper_key(paper) for paper in candidates if _paper_key(paper)}
    return len(keys)


def _fulltext_count(state: dict, selected: list[dict]) -> int:
    levels = state.get("evidence_levels", {})
    return sum(
        1
        for paper in selected
        if str(
            levels.get(str(paper.get("paper_id") or ""), paper.get("evidence_level"))
        )
        == "full_text"
    )


def _cache_hit_rate(state: dict) -> float | None:
    calls = _dict_items(state.get("tool_outputs"))
    if not calls:
        calls = _dict_items(state.get("tool_results"))
    cache_values = []
    for call in calls:
        metadata = call.get("metadata")
        if not isinstance(metadata, dict):
            continue
        if "sqlite_cache_hit" in metadata:
            cache_values.append(bool(metadata["sqlite_cache_hit"]))
        elif "cache_hit" in metadata:
            cache_values.append(bool(metadata["cache_hit"]))
    if not cache_values:
        return None
    return sum(cache_values) / len(cache_values) * 100


def _compression_reduction(state: dict) -> float | None:
    before_total = 0.0
    after_total = 0.0
    for item in _dict_items(state.get("context_compression_log")):
        before = _number(item.get("estimated_tokens_before"))
        after = _number(item.get("estimated_tokens_after"))
        if before is None or after is None:
            before_state = item.get("before") or {}
            after_state = item.get("after") or {}
            before = _number(before_state.get("paper_text_chars"))
            after = _number(after_state.get("paper_text_chars"))
        if before is None or after is None or before <= 0:
            continue
        before_total += before
        after_total += min(after, before)
    if before_total <= 0:
        return None
    return max(0.0, (before_total - after_total) / before_total * 100)


def _metric_percentage(result: dict, key: str) -> float | None:
    for metric in _dict_items(result.get("metrics")):
        if metric.get("key") == key:
            return _number(metric.get("score"))
    return None


def _paper_key(paper: dict) -> str:
    value = paper.get("paper_id") or paper.get("doi") or paper.get("title") or ""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def _dict_items(value) -> list[dict]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _number(value) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _row(label: str, value: str) -> dict[str, str]:
    return {"统计项": label, "结果": value}


def _count(value: int) -> str:
    return f"{value} 篇"


def _percentage(value: float | None) -> str:
    if value is None:
        return "暂无数据"
    rounded = round(value, 1)
    return f"{int(rounded)}%" if rounded.is_integer() else f"{rounded:.1f}%"
