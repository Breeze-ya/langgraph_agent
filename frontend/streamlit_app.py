from pathlib import Path
import sys
from uuid import uuid4

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.checkpoint.manager import fork_from_checkpoint, list_checkpoints, restore_from_checkpoint
from app.graph.workflow import continue_workflow_from_state, run_workflow
from app.integrations.zotero_mcp import warm_zotero_mcp_in_background
from app.memory.short_term import build_short_memory_view
from app.observability.node_timing import (
    format_duration,
    summarize_node_timings,
    timing_table_rows,
)
from frontend.evaluation_summary import build_task_statistics
from frontend.progress_view import (
    action_running_message,
    compact_action_label,
    compact_agent_label,
    compact_node_label,
    compact_step_label,
)
from frontend.report_export import build_markdown_export


def _selection_store_key(state: dict) -> str:
    checkpoint_id = state.get("latest_checkpoint_id", "current")
    return f"pending_selected_papers_{checkpoint_id}"


def _stored_selected_papers(state: dict) -> list[dict]:
    return st.session_state.get(_selection_store_key(state), [])


def _store_selected_papers(state: dict, papers: list[dict]) -> None:
    st.session_state[_selection_store_key(state)] = [dict(paper) for paper in papers]


def _reset_current_research() -> None:
    for key in list(st.session_state):
        if key in {"last_state", "upload_pdf_mode"} or key.startswith(
            "pending_selected_papers_"
        ):
            del st.session_state[key]


def _current_selected_papers(state: dict) -> list[dict]:
    return (
        _stored_selected_papers(state)
        or state.get("selected_papers")
        or state.get("review_items", [])
    )


def _editable_review_items(state):
    items = state.get("review_items", [])
    if state.get("review_type") == "selected_papers":
        return _selected_paper_editor(state)
    if state.get("review_type") == "long_term_memory":
        _render_long_term_memory_candidates(items)
        return items
    if state.get("review_type") == "memory_reuse":
        _render_prior_research(items)
        return items
    if not items:
        return []
    if all(isinstance(item, dict) for item in items):
        edited = st.data_editor(
            items,
            num_rows="dynamic",
            use_container_width=True,
            key=f"review_editor_{st.session_state.get('last_state', {}).get('latest_checkpoint_id', 'current')}",
        )
        return [dict(item) for item in edited]
    edited_text = st.text_area(
        "可编辑内容",
        value="\n\n".join(str(item) for item in items),
        height=240,
    )
    return [{"draft_outline": edited_text}]


def _render_long_term_memory_candidates(items: list[dict]) -> None:
    type_labels = {
        "user_preference": "研究偏好",
        "read_paper": "已读论文",
        "core_paper": "核心论文",
        "survey_template": "综述结构偏好",
        "survey_report": "完整综述报告",
    }
    for index, item in enumerate(items, start=1):
        memory_type = item.get("memory_type", "unknown")
        label = type_labels.get(memory_type, memory_type)
        with st.expander(f"{index}. {label}"):
            st.json(item.get("payload", {}))


def _render_prior_research(items: list[dict]) -> None:
    for index, item in enumerate(items, start=1):
        st.markdown(f"### 历史研究 {index}：{item.get('topic', '未命名主题')}")
        distance = item.get("distance")
        if distance is not None:
            st.caption(f"语义距离：{distance:.4f}，数值越小越相近。")

        papers = item.get("papers", [])
        with st.expander(f"上次使用的论文（{len(papers)} 篇）", expanded=False):
            if papers:
                st.dataframe(_paper_table_rows(papers), use_container_width=True)
            else:
                st.caption("上次没有保存论文记录。")

        with st.expander("上次综述报告", expanded=False):
            if item.get("report"):
                st.markdown(item["report"])
            else:
                st.caption("该历史记录保存于报告记忆功能上线之前，暂无完整报告。")
        if index < len(items):
            st.divider()


def _paper_key(paper) -> str:
    if not isinstance(paper, dict):
        return ""
    return str(
        paper.get("paper_id")
        or paper.get("doi")
        or paper.get("url")
        or paper.get("title")
        or ""
    )


def _paper_lookup(papers: list[dict]) -> dict[str, dict]:
    lookup = {}
    for paper in papers:
        if not isinstance(paper, dict):
            continue
        for key in (
            _paper_key(paper),
            str(paper.get("paper_id") or ""),
            str(paper.get("doi") or ""),
            str(paper.get("url") or ""),
            str(paper.get("title") or ""),
        ):
            if key:
                lookup[key] = paper
    return lookup


def _unique_papers(*paper_groups: list[dict]) -> list[dict]:
    unique = []
    seen = set()
    for papers in paper_groups:
        for paper in papers or []:
            if not isinstance(paper, dict):
                continue
            key = _paper_key(paper)
            if key and key not in seen:
                unique.append(paper)
                seen.add(key)
    return unique


def _candidate_pool(state: dict) -> list[dict]:
    review_papers = (
        state.get("review_items", [])
        if state.get("review_type") in {"selected_papers", "fulltext_required"}
        else []
    )
    return _unique_papers(
        state.get("ranked_papers", []),
        state.get("paper_candidates", []),
        review_papers,
        state.get("selected_papers", []),
    )


def _paper_row(paper: dict, checked: bool, checkbox_name: str) -> dict:
    return {
        checkbox_name: checked,
        "_paper_key": _paper_key(paper),
        "paper_id": paper.get("paper_id", ""),
        "title": paper.get("title", ""),
        "authors": ", ".join(paper.get("authors", [])),
        "year": paper.get("year", ""),
        "source": paper.get("source", ""),
        "evidence_level": paper.get("evidence_level", ""),
    }


def _rows_to_papers(rows, checkbox_name: str, paper_map: dict[str, dict]) -> list[dict]:
    if hasattr(rows, "to_dict"):
        rows = rows.to_dict(orient="records")
    selected = []
    for row in rows:
        row_dict = dict(row)
        paper_key = (
            row_dict.get("_paper_key")
            or row_dict.get("paper_id")
            or row_dict.get("title")
        )
        if row_dict.get(checkbox_name) and paper_key in paper_map:
            selected.append(dict(paper_map[paper_key]))
    return selected


def _selected_paper_editor(state: dict) -> list[dict]:
    selected_papers = _current_selected_papers(state)
    selected_keys = {_paper_key(paper) for paper in selected_papers}
    all_candidates = _candidate_pool(state)
    paper_map = _paper_lookup(all_candidates)

    st.markdown("**论文选择**")
    st.caption("勾选“选入核心”的论文会进入后续 Reading Agent；取消勾选就是删除。")
    if not all_candidates:
        st.warning("当前没有可选论文。请先执行检索或点击“扩展检索”。")
        _store_selected_papers(state, [])
        return []

    selector_rows = [
        _paper_row(paper, _paper_key(paper) in selected_keys, "选入核心")
        for paper in all_candidates
    ]
    edited_rows = st.data_editor(
        selector_rows,
        hide_index=True,
        use_container_width=True,
        disabled=[
            "_paper_key",
            "paper_id",
            "title",
            "authors",
            "year",
            "source",
            "evidence_level",
        ],
        column_order=["选入核心", "title", "authors", "year", "source", "evidence_level"],
        key=f"paper_selector_{state.get('latest_checkpoint_id', 'current')}",
    )
    selected = _rows_to_papers(edited_rows, "选入核心", paper_map)

    _store_selected_papers(state, selected)
    st.caption(f"当前已选 {len(selected)} 篇核心论文。保存后会使用这些论文进入后续 Reading Agent。")
    if not selected:
        st.warning("当前没有保留任何核心论文，保存后 Reading Agent 将没有论文可读。")
    return selected


def _save_uploaded_pdf(uploaded_file) -> str:
    upload_dir = PROJECT_ROOT / "data" / "papers" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(uploaded_file.name).name
    output_path = upload_dir / f"{uuid4().hex[:8]}_{safe_name}"
    output_path.write_bytes(uploaded_file.getbuffer())
    return str(output_path)


def _local_pdf_record(saved_path: str, original_name: str) -> dict:
    title = Path(original_name).stem
    paper_id = f"local_pdf:{Path(saved_path).stem}"
    return {
        "paper_id": paper_id,
        "path": saved_path,
        "title": title,
        "source": "local_pdf",
    }


def _local_pdf_paper(upload_record: dict) -> dict:
    return {
        "paper_id": upload_record["paper_id"],
        "title": upload_record["title"],
        "authors": [],
        "year": None,
        "abstract": None,
        "doi": None,
        "arxiv_id": None,
        "source": "local_pdf",
        "url": None,
        "pdf_url": None,
        "citation_count": 0,
        "relevance_score": 0.0,
        "local_pdf_path": upload_record["path"],
        "fulltext_available": True,
        "evidence_level": "full_text",
    }


def _append_local_pdf_to_selection(selected_papers: list[dict], upload_record: dict) -> list[dict]:
    local_paper = _local_pdf_paper(upload_record)
    return _unique_papers(selected_papers, [local_paper])


NODE_LABELS = {
    "memory_read": "读取相关长期记忆",
    "query_planner_agent": "Query Planner：重新规划检索式",
    "tool_router": "Tool Router：选择真实检索工具",
    "literature_search_tool": "真实 API 检索论文",
    "deterministic_processing": "去重、排序、筛选核心论文",
    "evidence_grading": "证据分级",
    "pdf_parse_tool": "解析上传 PDF",
    "reading_agent": "Reading Agent：阅读论文并生成笔记",
    "literature_matrix": "生成文献矩阵",
    "evidence_synthesis": "按章节整理原文证据",
    "writer_agent": "Writer Agent：生成综述草稿",
    "critic_agent": "Critic Agent：校验草稿",
    "final_report": "生成最终输出",
    "evaluation": "执行确定性质量评估",
    "memory_write": "生成长期记忆候选",
    "memory_reuse": "确认历史研究",
}

AGENT_LABELS = {
    "input_node": "Input：接收研究主题",
    "supervisor_agent": "Supervisor：规划任务",
    "query_planner_agent": "Query Planner：生成检索式",
    "tool_router": "Tool Router：选择检索工具",
    "literature_search_tool": "Literature Search：检索论文",
    "deterministic_processing_node": "Paper Processing：去重与排序",
    "evidence_grading_node": "Evidence Grading：证据分级",
    "remote_fulltext_tool": "Fulltext Tool：获取论文全文",
    "pdf_parse_tool": "PDF Parser：解析论文全文",
    "reading_agent": "Reading Agent：生成阅读笔记",
    "literature_matrix_node": "Literature Matrix：构建文献矩阵",
    "evidence_synthesis_node": "Evidence Synthesis：构建原文证据包",
    "writer_agent": "Writer Agent：生成综述",
    "critic_agent": "Critic Agent：校验综述",
    "final_report_node": "Final Report：生成最终报告",
    "evaluation_node": "Evaluation：评估本次运行",
    "human_review": "Human Review：等待人工审核",
    "human_config_review": "Config Review：等待配置",
    "memory_read_node": "Memory Read：读取长期记忆",
    "memory_write_node": "Memory Write：整理长期记忆",
}

STEP_LABELS = {
    "input_received": "接收研究主题",
    "supervisor_planning": "生成任务计划",
    "query_planning": "生成检索式",
    "tool_routing": "选择检索工具",
    "literature_search": "检索论文",
    "deterministic_processing": "去重、排序和筛选",
    "evidence_grading": "证据分级",
    "fulltext_required": "补充论文全文",
    "pdf_parse": "解析 PDF",
    "reading": "生成阅读笔记",
    "literature_matrix": "构建文献矩阵",
    "evidence_synthesis": "构建分章节原文证据",
    "writing": "生成综述草稿",
    "critic_review": "校验综述草稿",
    "final_report": "生成最终报告",
    "evaluation": "评估检索、证据、报告与系统表现",
    "evaluation_failed": "评估失败但工作流继续",
    "config_required": "等待外部配置",
    "human_review": "等待人工审核",
    "memory_read": "读取长期记忆",
    "memory_reuse_review": "确认历史论文和综述报告",
    "memory_reuse_approved": "已确认历史研究",
    "memory_reuse_ignored": "已忽略历史研究",
    "memory_write": "确认长期记忆候选",
    "memory_write_skipped": "没有可保存的长期记忆",
    "memory_saved": "长期记忆已写入",
    "memory_rejected": "长期记忆未保存",
    "memory_write_failed": "长期记忆写入失败",
}

REVIEW_SOURCE_PROGRESS = {
    "memory_reuse": ("memory_read_node", "memory_reuse_review"),
    "selected_papers": ("evidence_grading_node", "evidence_grading"),
    "fulltext_required": ("remote_fulltext_tool", "fulltext_required"),
    "literature_matrix": ("literature_matrix_node", "literature_matrix"),
    "draft_outline": ("writer_agent", "writing"),
    "final_report": ("critic_agent", "critic_review"),
}


def _node_label(node_name: str | None) -> str:
    if not node_name:
        return "-"
    return NODE_LABELS.get(node_name, node_name)


def _agent_label(agent_name: str | None) -> str:
    if not agent_name:
        return "-"
    return AGENT_LABELS.get(agent_name, agent_name)


def _step_label(step_name: str | None) -> str:
    if not step_name:
        return "-"
    return STEP_LABELS.get(step_name, step_name)


def _review_progress_source(state: dict) -> tuple[str | None, str | None]:
    agent_name = state.get("active_agent")
    step_name = state.get("current_step")
    if not (state.get("requires_user_action") and state.get("review_type")):
        return agent_name, step_name

    source_agent, source_step = REVIEW_SOURCE_PROGRESS.get(
        state.get("review_type"),
        (agent_name, step_name),
    )
    if agent_name in {None, "", "human_review"}:
        agent_name = source_agent
    if step_name in {None, "", "human_review"}:
        step_name = source_step
    return agent_name, step_name


def _render_state_overview(state: dict) -> None:
    memory_view = build_short_memory_view(state)
    waiting_for_review = bool(
        state.get("requires_user_action") and state.get("review_type")
    )
    active_agent, current_step_name = _review_progress_source(state)
    current_step = compact_step_label(current_step_name)
    if waiting_for_review:
        current_step = f"{current_step}（待审核）"
    next_step = (
        "等待审核"
        if waiting_for_review
        else compact_node_label(state.get("next_node"))
    )
    st.subheader("当前进度")
    col_agent, col_step, col_next, col_review = st.columns(4)
    col_agent.metric("当前 Agent", compact_agent_label(active_agent))
    col_step.metric("当前节点", current_step)
    col_next.metric("下一步", next_step)
    col_review.metric("最近操作", compact_action_label(state.get("review_status")))

    if state.get("requires_user_action") and state.get("review_type"):
        st.warning("工作流已暂停，正在等待你在下方审核区选择操作。")
    elif state.get("review_status") in {"memory_reuse_approved", "memory_reuse_ignored"}:
        st.info("工作流正在运行，正在继续规划并检索论文。")
    elif state.get("next_node") and state.get("next_node") not in {"end", "final_report"}:
        st.info("工作流等待继续。点击下方“执行下一步”继续运行。")

    with st.expander("当前任务短期记忆"):
        st.write(memory_view["conversation_summary"])
        memory_cols = st.columns(5)
        memory_cols[0].metric("消息数", len(memory_view["messages"]))
        memory_cols[1].metric("检索式", len(memory_view["search_queries"]))
        memory_cols[2].metric("核心论文", len(memory_view["selected_papers"]))
        memory_cols[3].metric("矩阵条目", len(memory_view["literature_matrix"]))
        memory_cols[4].metric("原文证据", memory_view["evidence_card_count"])

    _render_node_timings(state)

    compression_log = state.get("context_compression_log", [])
    if compression_log:
        with st.expander(f"上下文压缩记录（{len(compression_log)} 次）"):
            st.caption("这里只记录压缩阶段和数量变化，不保存完整论文、消息或工具原始内容。")
            st.dataframe(compression_log, hide_index=True, use_container_width=True)


def _render_node_timings(state: dict) -> None:
    timings = state.get("node_timings", [])
    if not timings:
        return

    summary = summarize_node_timings(timings)
    slowest = summary.get("slowest") or {}
    with st.expander("节点耗时统计"):
        timing_cols = st.columns(3)
        timing_cols[0].metric("已执行节点", summary["execution_count"])
        timing_cols[1].metric("节点累计耗时", format_duration(summary["total_ms"]))
        timing_cols[2].metric(
            "最慢节点",
            _node_label(slowest.get("node")),
            format_duration(slowest.get("duration_ms")),
            delta_color="off",
        )

        st.markdown("**执行明细**")
        st.dataframe(
            timing_table_rows(timings),
            hide_index=True,
            use_container_width=True,
        )

        st.markdown("**按节点汇总**")
        aggregate_rows = [
            {
                "节点": _node_label(item["node"]),
                "调用次数": item["calls"],
                "累计耗时": format_duration(item["total_ms"]),
                "平均耗时": format_duration(item["average_ms"]),
                "最慢一次": format_duration(item["max_ms"]),
            }
            for item in summary["by_node"]
        ]
        st.dataframe(aggregate_rows, hide_index=True, use_container_width=True)
        st.caption("累计耗时只统计节点实际执行时间，不包含等待人工审核的停留时间。详细日志保存在 data/logs/workflow.log。")


def _render_checkpoint_history(state: dict | None) -> None:
    st.sidebar.subheader("本次运行 Checkpoint")
    if not state or not state.get("run_id"):
        st.sidebar.caption("开始运行后，这里会按 run_id 显示本次运行的全部节点存档。")
        return

    run_id = state["run_id"]
    checkpoints = list_checkpoints(run_id=run_id, limit=None)
    st.sidebar.caption(f"run_id：{run_id}")
    st.sidebar.caption(f"共 {len(checkpoints)} 个 checkpoint，按执行顺序排列。")
    if not checkpoints:
        st.sidebar.warning("当前 run_id 暂无 checkpoint，请重新开始一次运行。")
        return

    latest_checkpoint_id = state.get("latest_checkpoint_id")
    for index, checkpoint in enumerate(checkpoints, start=1):
        current_marker = " · 当前" if checkpoint["checkpoint_id"] == latest_checkpoint_id else ""
        label = (
            f"{index}. {checkpoint['node']} | "
            f"{checkpoint['summary'].get('current_step', '-')}{current_marker}"
        )
        with st.sidebar.expander(label):
            st.caption(checkpoint["created_at"])
            st.caption(checkpoint["checkpoint_id"])
            st.json(checkpoint["summary"])
            if st.button("恢复到该节点", key=f"restore_{checkpoint['checkpoint_id']}"):
                st.session_state["last_state"] = restore_from_checkpoint(
                    checkpoint["checkpoint_id"]
                )
                st.rerun()

            fork_topic = st.text_input(
                "修改研究主题",
                value=checkpoint["summary"].get("research_topic") or "",
                key=f"topic_{checkpoint['checkpoint_id']}",
            )
            if st.button("从此处新建运行分支", key=f"fork_{checkpoint['checkpoint_id']}"):
                forked = fork_from_checkpoint(
                    checkpoint["checkpoint_id"],
                    {"research_topic": fork_topic} if fork_topic else {},
                )
                st.session_state["last_state"] = forked
                st.rerun()


def _parsed_pdf_rows(parsed_papers: dict[str, str]) -> list[dict]:
    return [
        {
            "paper_id": paper_id,
            "解析字符数": len(text or ""),
            "预览": (text or "")[:120],
        }
        for paper_id, text in parsed_papers.items()
    ]


def _paper_table_rows(papers: list[dict]) -> list[dict]:
    return [
        {
            "title": paper.get("title"),
            "authors": ", ".join(paper.get("authors", [])),
            "year": paper.get("year"),
            "source": paper.get("source"),
            "evidence_level": paper.get("evidence_level"),
            "local_pdf_path": paper.get("local_pdf_path", ""),
        }
        for paper in papers
    ]


def _critic_review_views(state: dict) -> tuple[dict, list[dict]]:
    reflection = state.get("reflection_result", {})
    is_current = bool(
        reflection
        and (
            state.get("active_agent") == "critic_agent"
            or state.get("current_step") == "critic_review"
        )
    )
    history = [dict(item) for item in state.get("critic_history", [])]
    if reflection and not is_current:
        history.append(
            {
                "review_round": len(history) + 1,
                "critic_mode": state.get("critic_mode", ""),
                "result": reflection,
            }
        )
    return (reflection if is_current else {}), history


def _render_evaluation_result(state: dict, result: dict) -> None:
    st.subheader("本次任务统计")
    st.dataframe(
        build_task_statistics(state, result),
        hide_index=True,
        width="stretch",
        column_config={
            "统计项": st.column_config.TextColumn("统计项", width="medium"),
            "结果": st.column_config.TextColumn("结果", width="medium"),
        },
    )


st.set_page_config(page_title="论文综述 Agent", layout="wide")
st.title("LangGraph 论文综述 Agent")

state = st.session_state.get("last_state")

if state:
    if st.sidebar.button("新建研究", use_container_width=True):
        _reset_current_research()
        st.rerun()
        st.stop()
else:
    start_panel = st.empty()
    with start_panel.container():
        topic = st.text_input("研究主题", value="RAG evaluation")
        use_zotero_mcp = st.toggle(
            "启用 Zotero MCP",
            value=False,
            help="开启后先检索本机 Zotero 文献库，再使用 arXiv 补充；关闭后只使用 arXiv。",
        )
        if use_zotero_mcp:
            warm_zotero_mcp_in_background()
            st.caption("本地优先模式：Zotero 需要保持运行，并已开启本地 API。")

        if st.button("开始运行", type="primary"):
            with st.spinner("Agent 正在执行检索流程..."):
                st.session_state["last_state"] = run_workflow(
                    topic,
                    use_zotero_mcp=use_zotero_mcp,
                )
            st.rerun()
            st.stop()

_render_checkpoint_history(state)

if state:
    _render_state_overview(state)

    for memory_warning in state.get("memory_warnings", []):
        st.warning(memory_warning)

    for search_warning in state.get("search_warnings", []):
        st.warning(search_warning)

    if state.get("review_status") == "memory_saved":
        st.success(
            f"长期记忆已保存：SQLite {state.get('memory_saved_count', 0)} 条，"
            f"Chroma 索引 {state.get('memory_indexed_count', 0)} 条。"
        )

    if state.get("config_required"):
        st.warning(state.get("config_message", "缺少外部配置，请配置后继续。"))
        st.caption(f"恢复节点：{state.get('resume_node', '-')}")
        if st.button("我已配置，继续执行"):
            with st.spinner("正在确认配置状态..."):
                st.session_state["last_state"] = continue_workflow_from_state(
                    state,
                    start_node="human_config_review",
                    state_updates={"human_action": "config_done"},
                    max_steps=50,
                )
                st.rerun()

    if state.get("requires_user_action") and state.get("review_type"):
        st.subheader("人工审核")
        st.write(state.get("review_message", "请确认当前结果。"))
        st.caption(f"审核类型：{state.get('review_type')}")
        edited_review_items = _editable_review_items(state)
        if state.get("review_type") == "selected_papers":
            current_review_items = _stored_selected_papers(state) or edited_review_items
        else:
            current_review_items = edited_review_items
        feedback = st.text_area("用户反馈", value=state.get("human_feedback", ""))
        if st.session_state.get("upload_pdf_mode"):
            if state.get("review_type") == "fulltext_required":
                st.info("请上传当前无法自动获取全文论文的 PDF。上传后会绑定到该论文并继续 Reading Agent。")
                upload_mode = "绑定到已有候选论文"
            else:
                st.info("默认会把上传 PDF 作为补充文献加入当前核心论文集，并参与后续 Reading Agent。")
                upload_mode = st.radio(
                    "PDF 导入方式",
                    options=["作为本地 PDF 新论文导入", "绑定到已有候选论文"],
                    horizontal=True,
                )
            uploaded_pdf = st.file_uploader("选择 PDF 文件", type=["pdf"])
            paper_options = {}
            selected_label = None
            if upload_mode == "绑定到已有候选论文":
                paper_options = {
                    f"{paper.get('title', 'Untitled')} ({paper.get('paper_id')})": paper.get(
                        "paper_id"
                    )
                    for paper in current_review_items
                    if paper.get("paper_id")
                }
                selected_label = st.selectbox(
                    "PDF 对应论文",
                    options=list(paper_options.keys()),
                    disabled=not paper_options,
                )
            upload_cols = st.columns(2)
            can_parse_pdf = bool(
                uploaded_pdf
                and (
                    upload_mode == "作为本地 PDF 新论文导入"
                    or paper_options
                )
            )
            if upload_cols[0].button("加入核心论文集，解析 PDF 并继续", disabled=not can_parse_pdf):
                saved_path = _save_uploaded_pdf(uploaded_pdf)
                if upload_mode == "作为本地 PDF 新论文导入":
                    upload_record = _local_pdf_record(saved_path, uploaded_pdf.name)
                    submitted_review_items = _append_local_pdf_to_selection(
                        current_review_items,
                        upload_record,
                    )
                else:
                    upload_record = {
                        "paper_id": paper_options.get(selected_label),
                        "path": saved_path,
                    }
                    submitted_review_items = current_review_items
                _store_selected_papers(state, submitted_review_items)
                with st.spinner("正在解析 PDF 并继续工作流..."):
                    st.session_state["last_state"] = continue_workflow_from_state(
                        state,
                        start_node="human_review",
                        state_updates={
                            "human_action": "upload_pdf",
                            "human_feedback": feedback,
                            "edited_review_items": submitted_review_items,
                            "uploaded_pdfs": [upload_record],
                        },
                        max_steps=50,
                    )
                st.session_state["upload_pdf_mode"] = False
                st.rerun()
                st.stop()
            if upload_cols[1].button("取消上传"):
                st.session_state["upload_pdf_mode"] = False
                st.rerun()
                st.stop()

        action_cols = st.columns(5)
        reject_label = (
            "不保存长期记忆"
            if state.get("review_type") == "long_term_memory"
            else "忽略历史记录并继续检索"
            if state.get("review_type") == "memory_reuse"
            else "剔除当前矩阵并继续"
            if state.get("review_type") == "literature_matrix"
            else "放弃这些论文并继续"
            if state.get("review_type") == "fulltext_required"
            else "拒绝并重规划"
        )
        approve_label = (
            "确认写入长期记忆"
            if state.get("review_type") == "long_term_memory"
            else "确认历史记录并继续检索"
            if state.get("review_type") == "memory_reuse"
            else "通过并继续"
        )
        action_labels = [
            ("approve", approve_label),
            ("reject", reject_label),
            ("edit", "保存编辑"),
            ("expand_search", "扩展检索"),
            ("upload_pdf", "上传 PDF"),
        ]
        for column, (action, label) in zip(action_cols, action_labels):
            if action in state.get("allowed_actions", []) and column.button(label):
                if action == "upload_pdf":
                    _store_selected_papers(state, current_review_items)
                    st.session_state["upload_pdf_mode"] = True
                    st.rerun()
                    st.stop()
                with st.spinner(
                    action_running_message(action, state.get("review_type"))
                ):
                    st.session_state["last_state"] = continue_workflow_from_state(
                        state,
                        start_node="human_review",
                        state_updates={
                            "human_action": action,
                            "human_feedback": feedback,
                            "edited_review_items": current_review_items
                            if action in {"approve", "edit", "reject"}
                            else None,
                        },
                        max_steps=50,
                    )
                st.rerun()
                st.stop()

    if (
        state
        and not state.get("requires_user_action")
        and state.get("next_node")
        and state.get("next_node") not in {"end", "final_report"}
    ):
        st.info(
            f"下一步：{_node_label(state.get('next_node'))}。"
            "这一步可能需要调用真实 API，耗时会更久。"
        )
        if st.button("执行下一步", type="primary"):
            with st.spinner("正在执行下一步真实 API 流程..."):
                st.session_state["last_state"] = continue_workflow_from_state(
                    state,
                    start_node=state.get("next_node"),
                )
            st.rerun()
            st.stop()

    if state.get("final_report"):
        st.subheader("综述报告")
        st.markdown(state["final_report"])
        report_data, report_filename = build_markdown_export(state)
        st.download_button(
            "导出 Markdown",
            data=report_data,
            file_name=report_filename,
            mime="text/markdown; charset=utf-8",
            key=f"download_report_{state.get('run_id', 'current')}",
            type="primary",
        )
        if state.get("evaluation_result"):
            _render_evaluation_result(state, state["evaluation_result"])
        elif state.get("evaluation_warnings"):
            st.subheader("评估结果")
            for warning in state["evaluation_warnings"]:
                st.warning(warning)
    else:
        if state.get("memory_context"):
            with st.expander("本次任务已加载的长期记忆"):
                st.caption(
                    f"Chroma 语义命中 {state.get('memory_semantic_match_count', 0)} 条；"
                    "展示内容已从 SQLite 权威数据回读。"
                )
                st.text(state["memory_context"])

        st.subheader("检索计划")
        if state.get("search_plan"):
            for item in state.get("search_plan", []):
                st.write(f"- {item}")
        else:
            st.caption("暂无检索计划。")

        st.subheader("检索式")
        if state.get("search_queries"):
            for query in state.get("search_queries", []):
                st.code(query, language="text")
        else:
            st.caption("暂无检索式。扩展检索后点击“执行下一步”会重新生成。")

        if state.get("selected_papers"):
            st.subheader("当前核心论文集")
            st.dataframe(
                _paper_table_rows(state["selected_papers"]),
                use_container_width=True,
            )

        st.subheader("论文候选列表")
        papers = _candidate_pool(state)
        if papers:
            st.dataframe(_paper_table_rows(papers), use_container_width=True)

        if state.get("evidence_levels"):
            st.subheader("证据等级")
            st.json(state["evidence_levels"])

        if state.get("parsed_papers"):
            st.subheader("已解析 PDF")
            st.dataframe(
                _parsed_pdf_rows(state["parsed_papers"]),
                use_container_width=True,
            )

        if state.get("reading_warnings"):
            st.subheader("阅读提示")
            for warning in state["reading_warnings"]:
                st.warning(warning)

        if state.get("literature_matrix"):
            st.subheader("文献矩阵")
            st.dataframe(state["literature_matrix"], use_container_width=True)

        if state.get("evidence_cards"):
            with st.expander(f"原文证据卡（{len(state['evidence_cards'])} 条）"):
                st.caption("Writer 将按章节使用这些带论文 ID 和页码的原文片段，而不是只根据文献矩阵扩写。")
                st.dataframe(state["evidence_cards"], use_container_width=True)

        if state.get("section_evidence"):
            with st.expander("分章节证据规划"):
                for section in state["section_evidence"]:
                    st.markdown(f"**{section.get('section', '未命名章节')}**")
                    st.caption(
                        f"{section.get('focus', '')}｜"
                        f"覆盖论文 {len(section.get('paper_ids', []))} 篇｜"
                        f"原文证据 {len(section.get('evidence_cards', []))} 条"
                    )

        if state.get("draft_report"):
            st.subheader("综述正文草稿")
            st.markdown(state["draft_report"])

        current_critic_result, critic_history = _critic_review_views(state)
        if critic_history:
            with st.expander(f"历史 Critic 校验（{len(critic_history)} 次）"):
                for review in critic_history:
                    st.markdown(f"**第 {review.get('review_round', '-')} 轮**")
                    st.json(review.get("result", review))

        if current_critic_result:
            st.subheader("Critic 校验结果")
            st.json(current_critic_result)
else:
    st.info("输入研究主题后点击开始运行。")
