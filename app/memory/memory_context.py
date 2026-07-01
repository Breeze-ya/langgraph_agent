import json


def topic_query(table: str) -> str:
    order_column = (
        "updated_at"
        if table in {"user_preferences", "survey_templates", "survey_reports"}
        else "created_at"
    )
    return f"""
        SELECT * FROM {table}
        WHERE lower(topic) = lower(?)
           OR lower(topic) LIKE lower(?)
           OR lower(?) LIKE '%' || lower(topic) || '%'
        ORDER BY {order_column} DESC
        LIMIT 10
    """


def topic_parameters(topic: str) -> tuple[str, str, str]:
    return topic, f"%{topic}%", topic


def format_memory_context(
    topic: str,
    preferences: list[tuple],
    read_papers: list[tuple],
    core_papers: list[tuple],
    templates: list[tuple],
    reports: list[tuple],
) -> str:
    if not any((preferences, read_papers, core_papers, templates, reports)):
        return ""

    lines = [f"与“{topic}”相关的已确认长期记忆："]
    for row in preferences:
        keywords = "、".join(json.loads(row[1])) or "未记录"
        lines.append(
            f"- 研究偏好（{row[0]}）：关键词={keywords}；"
            f"年份={_year_range_text(row[2], row[3])}；引用格式={row[4]}"
        )
    for row in core_papers:
        lines.append(f"- 核心论文：{row[2]}（{row[6] or '年份未知'}，{row[7]}）")
    for row in read_papers:
        lines.append(f"- 已读论文：{row[2]}（{row[6] or '年份未知'}，{row[7]}）")
    for row in templates:
        lines.append(f"- 偏好综述结构：{row[1]}")
    for row in reports:
        lines.append(f"- 已有综述报告（{row[0]}）：已加载，可供本次检索参考")
    return "\n".join(lines)


def _year_range_text(year_start: int | None, year_end: int | None) -> str:
    if year_start and year_end:
        return f"{year_start}-{year_end}"
    if year_start:
        return f"{year_start} 起"
    if year_end:
        return f"截至 {year_end}"
    return "未限制"
