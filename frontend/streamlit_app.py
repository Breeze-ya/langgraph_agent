from pathlib import Path
import sys
from uuid import uuid4

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.checkpoint.manager import fork_from_checkpoint, list_checkpoints, restore_from_checkpoint
from app.graph.workflow import continue_workflow_from_state, run_workflow


def _selection_store_key(state: dict) -> str:
    checkpoint_id = state.get("latest_checkpoint_id", "current")
    return f"pending_selected_papers_{checkpoint_id}"


def _stored_selected_papers(state: dict) -> list[dict]:
    return st.session_state.get(_selection_store_key(state), [])


def _store_selected_papers(state: dict, papers: list[dict]) -> None:
    st.session_state[_selection_store_key(state)] = [dict(paper) for paper in papers]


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


def _paper_key(paper: dict) -> str:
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
            key = _paper_key(paper)
            if key and key not in seen:
                unique.append(paper)
                seen.add(key)
    return unique


def _candidate_pool(state: dict) -> list[dict]:
    return _unique_papers(
        state.get("ranked_papers", []),
        state.get("paper_candidates", []),
        state.get("review_items", []),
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


ACTION_STATUS_LABELS = {
    "approved": "已通过，等待执行下一步",
    "edited": "已保存编辑，等待执行下一步",
    "rejected": "已拒绝，等待 Supervisor 重新规划",
    "expand_search": "已记录扩展检索要求，等待重新生成检索式",
    "upload_pdf": "已收到 PDF，等待解析或已进入解析流程",
    "config_done": "配置已确认，等待恢复工作流",
}


NODE_LABELS = {
    "query_planner_agent": "Query Planner：重新规划检索式",
    "tool_router": "Tool Router：选择真实检索工具",
    "literature_search_tool": "真实 API 检索论文",
    "deterministic_processing": "去重、排序、筛选核心论文",
    "evidence_grading": "证据分级",
    "pdf_parse_tool": "解析上传 PDF",
    "reading_agent": "Reading Agent：阅读论文并生成笔记",
    "literature_matrix": "生成文献矩阵",
    "writer_agent": "Writer Agent：生成综述草稿",
    "critic_agent": "Critic Agent：校验草稿",
    "final_report": "生成最终输出",
}


def _node_label(node_name: str | None) -> str:
    if not node_name:
        return "-"
    return NODE_LABELS.get(node_name, node_name)


def _render_state_overview(state: dict) -> None:
    st.subheader("当前进度")
    col_agent, col_step, col_next, col_review = st.columns(4)
    col_agent.metric("当前 Agent", state.get("active_agent", "-"))
    col_step.metric("当前节点", state.get("current_step", "-"))
    col_next.metric("下一步", _node_label(state.get("next_node")))
    col_review.metric("最近操作", ACTION_STATUS_LABELS.get(state.get("review_status"), "-"))

    if state.get("requires_user_action") and state.get("review_type"):
        st.warning("工作流已暂停，正在等待你在下方审核区选择操作。")
    elif state.get("next_node") and state.get("next_node") not in {"end", "final_report"}:
        st.success("你的操作已保存。点击下方“执行下一步”后，工作流会继续推进。")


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


st.set_page_config(page_title="论文综述 Agent", layout="wide")
st.title("LangGraph 论文综述 Agent")

topic = st.text_input("研究主题", value="RAG evaluation")

if st.button("开始运行", type="primary"):
    with st.spinner("Agent 正在执行检索流程..."):
        st.session_state["last_state"] = run_workflow(topic)

state = st.session_state.get("last_state")

st.sidebar.subheader("Checkpoint 历史")
for checkpoint in list_checkpoints()[:10]:
    label = (
        f"{checkpoint['node']} | "
        f"{checkpoint['created_at']} | "
        f"{checkpoint['summary'].get('current_step', '-')}"
    )
    with st.sidebar.expander(label):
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
        if st.button("从此处重新执行", key=f"fork_{checkpoint['checkpoint_id']}"):
            forked = fork_from_checkpoint(
                checkpoint["checkpoint_id"],
                {"research_topic": fork_topic} if fork_topic else {},
            )
            st.session_state["last_state"] = forked
            st.rerun()

if state:
    _render_state_overview(state)

    if state.get("config_required"):
        st.warning(state.get("config_message", "缺少外部配置，请配置后继续。"))
        st.caption(f"恢复节点：{state.get('resume_node', '-')}")
        if st.button("我已配置，继续执行"):
            with st.spinner("正在确认配置状态..."):
                st.session_state["last_state"] = continue_workflow_from_state(
                    state,
                    start_node="human_config_review",
                    state_updates={"human_action": "config_done"},
                    max_steps=1,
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
                        max_steps=2,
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
            "剔除当前矩阵并继续"
            if state.get("review_type") == "literature_matrix"
            else "放弃这些论文并继续"
            if state.get("review_type") == "fulltext_required"
            else "拒绝并重规划"
        )
        action_labels = [
            ("approve", "通过并继续"),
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
                with st.spinner("正在保存你的操作..."):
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
                        max_steps=1,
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
        st.dataframe(_paper_table_rows(state["selected_papers"]), use_container_width=True)

    st.subheader("论文候选列表")
    papers = _candidate_pool(state)
    if papers:
        st.dataframe(_paper_table_rows(papers), use_container_width=True)

    if state.get("evidence_levels"):
        st.subheader("证据等级")
        st.json(state["evidence_levels"])

    if state.get("parsed_papers"):
        st.subheader("已解析 PDF")
        st.dataframe(_parsed_pdf_rows(state["parsed_papers"]), use_container_width=True)

    if state.get("reading_warnings"):
        st.subheader("阅读提示")
        for warning in state["reading_warnings"]:
            st.warning(warning)

    if state.get("literature_matrix"):
        st.subheader("文献矩阵")
        st.dataframe(state["literature_matrix"], use_container_width=True)

    if state.get("draft_outline"):
        st.subheader("综述大纲")
        st.markdown(state["draft_outline"])

    if state.get("draft_report"):
        st.subheader("综述正文草稿")
        st.markdown(state["draft_report"])

    if state.get("reflection_result"):
        st.subheader("Critic 校验结果")
        st.json(state["reflection_result"])

    st.subheader("最终输出")
    st.markdown(state.get("final_report", ""))
else:
    st.info("输入研究主题后点击开始运行。")
