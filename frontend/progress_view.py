"""前端进度卡片使用的紧凑文案。"""

COMPACT_AGENT_LABELS = {
    "input_node": "主题接收",
    "supervisor_agent": "任务规划",
    "query_planner_agent": "查询规划",
    "tool_router": "工具路由",
    "literature_search_tool": "论文检索",
    "deterministic_processing_node": "论文筛选",
    "evidence_grading_node": "证据分级",
    "remote_fulltext_tool": "全文获取",
    "pdf_parse_tool": "PDF 解析",
    "reading_agent": "论文阅读",
    "literature_matrix_node": "文献矩阵",
    "evidence_synthesis_node": "证据整理",
    "writer_agent": "综述写作",
    "critic_agent": "质量校验",
    "final_report_node": "报告生成",
    "evaluation_node": "质量评估",
    "human_review": "人工审核",
    "human_config_review": "配置确认",
    "memory_read_node": "记忆读取",
    "memory_write_node": "记忆写入",
}

COMPACT_STEP_LABELS = {
    "input_received": "主题接收",
    "supervisor_planning": "任务规划",
    "query_planning": "检索规划",
    "tool_routing": "工具选择",
    "literature_search": "论文检索",
    "deterministic_processing": "论文筛选",
    "evidence_grading": "证据分级",
    "fulltext_required": "补充全文",
    "pdf_parse": "PDF 解析",
    "reading": "论文阅读",
    "literature_matrix": "文献矩阵",
    "evidence_synthesis": "证据整理",
    "writing": "综述写作",
    "critic_review": "质量校验",
    "final_report": "报告生成",
    "evaluation": "质量评估",
    "evaluation_failed": "评估失败",
    "config_required": "等待配置",
    "human_review": "人工审核",
    "memory_read": "记忆读取",
    "memory_reuse_review": "历史确认",
    "memory_reuse_approved": "继续检索",
    "memory_reuse_ignored": "重新检索",
    "memory_write": "记忆确认",
    "memory_write_skipped": "无需保存",
    "memory_saved": "记忆已保存",
    "memory_rejected": "记忆未保存",
    "memory_write_failed": "保存失败",
}

COMPACT_NODE_LABELS = {
    "memory_read": "记忆读取",
    "query_planner_agent": "查询规划",
    "tool_router": "工具路由",
    "literature_search_tool": "论文检索",
    "deterministic_processing": "论文筛选",
    "evidence_grading": "证据分级",
    "pdf_parse_tool": "PDF 解析",
    "reading_agent": "论文阅读",
    "literature_matrix": "文献矩阵",
    "evidence_synthesis": "证据整理",
    "writer_agent": "综述写作",
    "critic_agent": "质量校验",
    "final_report": "报告生成",
    "evaluation": "质量评估",
    "memory_write": "记忆写入",
    "memory_reuse": "历史确认",
    "end": "已完成",
}

COMPACT_ACTION_LABELS = {
    "approved": "等待继续",
    "edited": "编辑已保存",
    "rejected": "重新规划",
    "expand_search": "扩展检索",
    "upload_pdf": "PDF 处理中",
    "config_done": "配置已确认",
    "memory_saved": "记忆已保存",
    "memory_rejected": "记忆未保存",
    "memory_save_failed": "保存失败",
    "memory_reuse_approved": "正在运行",
    "memory_reuse_ignored": "正在运行",
}


def action_running_message(action: str, review_type: str | None) -> str:
    """返回人工审核动作执行期间的统一运行态提示。"""
    if review_type == "memory_reuse":
        return (
            "正在运行：已忽略历史记录，正在重新检索..."
            if action == "reject"
            else "正在运行：已确认历史研究，正在继续检索..."
        )
    if review_type == "long_term_memory":
        return (
            "正在运行：已跳过长期记忆，正在完成流程..."
            if action == "reject"
            else "正在运行：正在写入长期记忆..."
        )

    messages = {
        "approve": "正在运行：已确认当前结果，正在继续工作流...",
        "reject": "正在运行：已拒绝当前结果，正在重新规划...",
        "edit": "正在运行：已应用编辑，正在继续工作流...",
        "expand_search": "正在运行：正在扩展检索...",
    }
    return messages.get(action, "正在运行：正在继续工作流...")


def _compact_label(labels: dict[str, str], value: str | None) -> str:
    if not value:
        return "-"
    return labels.get(value, value)


def compact_agent_label(agent_name: str | None) -> str:
    return _compact_label(COMPACT_AGENT_LABELS, agent_name)


def compact_step_label(step_name: str | None) -> str:
    return _compact_label(COMPACT_STEP_LABELS, step_name)


def compact_node_label(node_name: str | None) -> str:
    return _compact_label(COMPACT_NODE_LABELS, node_name)


def compact_action_label(status: str | None) -> str:
    return _compact_label(COMPACT_ACTION_LABELS, status)
