from streamlit.testing.v1 import AppTest

from frontend.progress_view import action_running_message


def test_all_review_actions_use_running_messages_instead_of_saving_messages():
    cases = [
        ("approve", "selected_papers"),
        ("reject", "selected_papers"),
        ("edit", "selected_papers"),
        ("expand_search", "selected_papers"),
        ("approve", "memory_reuse"),
        ("reject", "memory_reuse"),
        ("approve", "long_term_memory"),
        ("reject", "long_term_memory"),
    ]

    for action, review_type in cases:
        message = action_running_message(action, review_type)
        assert message.startswith("正在运行：")
        assert "保存你的操作" not in message


def test_frontend_always_uses_full_system_without_mode_selector():
    app = AppTest.from_file("frontend/streamlit_app.py")

    app.run(timeout=20)

    assert not app.exception
    assert all(selectbox.label != "运行模式" for selectbox in app.selectbox)


def test_review_pause_displays_last_business_agent_instead_of_human_review():
    app = AppTest.from_file("frontend/streamlit_app.py")
    app.session_state["last_state"] = {
        "run_id": "frontend-progress-test",
        "active_agent": "evidence_grading_node",
        "current_step": "evidence_grading",
        "next_node": "end",
        "requires_user_action": True,
        "review_type": "selected_papers",
        "review_message": "请确认核心论文。",
        "review_items": [],
        "allowed_actions": ["approve"],
    }

    app.run(timeout=20)

    assert not app.exception
    assert app.metric[0].value == "证据分级"
    assert app.metric[1].value == "证据分级（待审核）"
    assert app.metric[2].value == "等待审核"


def test_long_term_memory_review_has_explicit_save_and_reject_actions():
    app = AppTest.from_file("frontend/streamlit_app.py")
    app.session_state["last_state"] = {
        "run_id": "long-term-memory-frontend-test",
        "active_agent": "memory_write_node",
        "current_step": "memory_write",
        "next_node": "end",
        "requires_user_action": True,
        "review_type": "long_term_memory",
        "review_message": "请确认以下内容是否写入长期记忆。",
        "review_items": [
            {
                "memory_type": "user_preference",
                "payload": {
                    "topic": "RAG evaluation",
                    "citation_style": "gbt7714",
                },
            }
        ],
        "allowed_actions": ["approve", "reject"],
        "final_report": "# Report",
    }

    app.run(timeout=20)
    button_labels = [button.label for button in app.button]

    assert not app.exception
    assert "确认写入长期记忆" in button_labels
    assert "不保存长期记忆" in button_labels


def test_legacy_checkpoint_human_review_state_is_mapped_to_source_agent():
    app = AppTest.from_file("frontend/streamlit_app.py")
    app.session_state["last_state"] = {
        "run_id": "legacy-frontend-progress-test",
        "active_agent": "human_review",
        "current_step": "human_review",
        "next_node": "end",
        "requires_user_action": True,
        "review_type": "selected_papers",
        "review_message": "请确认核心论文。",
        "review_items": [],
        "allowed_actions": ["approve"],
    }

    app.run(timeout=20)

    assert not app.exception
    assert app.metric[0].value == "证据分级"
    assert app.metric[1].value == "证据分级（待审核）"
    assert app.metric[2].value == "等待审核"


def test_final_view_only_displays_survey_report():
    app = AppTest.from_file("frontend/streamlit_app.py")
    app.session_state["last_state"] = {
        "run_id": "final-report-frontend-test",
        "active_agent": "final_report_node",
        "current_step": "final_report",
        "next_node": "end",
        "draft_outline": "# 内部大纲",
        "draft_report": "# 正文草稿",
        "reflection_result": {"pass": True},
        "literature_matrix": [{"paper_id": "paper-1"}],
        "final_report": "# 完整综述报告",
    }

    app.run(timeout=20)
    subheaders = [subheader.value for subheader in app.subheader]

    assert not app.exception
    assert "综述报告" in subheaders
    assert "综述大纲" not in subheaders
    assert "综述正文草稿" not in subheaders
    assert "Critic 校验结果" not in subheaders
    assert "文献矩阵" not in subheaders
    assert "最终输出" not in subheaders
    assert any(
        button.proto.label == "导出 Markdown"
        for button in app.get("download_button")
    )


def test_final_view_displays_compact_task_statistics():
    app = AppTest.from_file("frontend/streamlit_app.py")
    app.session_state["last_state"] = {
        "run_id": "evaluation-frontend-test",
        "active_agent": "evaluation_node",
        "current_step": "evaluation",
        "next_node": "memory_write",
        "final_report": "# 完整综述报告",
        "paper_candidates": [{"paper_id": "paper-1"}, {"paper_id": "paper-1"}],
        "ranked_papers": [{"paper_id": "paper-1"}],
        "selected_papers": [{"paper_id": "paper-1", "evidence_level": "full_text"}],
        "evidence_levels": {"paper-1": "full_text"},
        "tool_outputs": [{"metadata": {"cache_hit": True}}],
        "context_compression_log": [
            {"estimated_tokens_before": 100, "estimated_tokens_after": 60}
        ],
        "evaluation_result": {
            "status": "passed",
            "overall_score": 92.5,
            "evaluation_version": "phase1-v1",
            "dimensions": [
                {"key": "retrieval", "score": 100},
                {"key": "evidence", "score": 90},
                {"key": "report", "score": 90},
                {"key": "system", "score": 85},
            ],
            "hard_gates": [
                {
                    "label": "候选论文只能来自 arXiv",
                    "passed": True,
                    "reason": "全部远程候选均来自 arXiv。",
                }
            ],
            "metrics": [{"key": "matrix_citation_coverage", "score": 87}],
            "warnings": [],
            "llm_usage_summary": {
                "calls": 2,
                "input_tokens": 1000,
                "output_tokens": 500,
                "total_tokens": 1500,
                "estimated_cost": 0.01,
                "currency": "CNY",
            },
            "llm_judge": {
                "status": "completed",
                "model": "judge-model",
                "groundedness_score": 90,
                "synthesis_score": 85,
                "coverage_score": 88,
                "hallucination_risk_score": 10,
                "unsupported_claims": [],
                "recommendations": [],
            },
        },
    }

    app.run(timeout=20)
    subheaders = [subheader.value for subheader in app.subheader]

    assert not app.exception
    assert "本次任务统计" in subheaders
    evaluation_score_labels = {
        "总体结果",
        "总分",
        "检索",
        "证据",
        "综述",
        "证据支持度",
        "幻觉风险",
    }
    assert not evaluation_score_labels.intersection(metric.label for metric in app.metric)
    assert any("最终报告引用覆盖率" in frame.value.to_string() for frame in app.dataframe)


def test_memory_reuse_review_displays_prior_papers_and_report():
    app = AppTest.from_file("frontend/streamlit_app.py")
    app.session_state["last_state"] = {
        "run_id": "memory-reuse-frontend-test",
        "active_agent": "memory_read_node",
        "current_step": "memory_reuse_review",
        "next_node": "end",
        "requires_user_action": True,
        "review_type": "memory_reuse",
        "review_message": "发现历史研究，请确认。",
        "review_items": [
            {
                "topic": "RAG evaluation",
                "papers": [
                    {
                        "paper_id": "paper-001",
                        "title": "RAG Evaluation Benchmark",
                        "authors": ["Alice"],
                        "year": 2025,
                        "evidence_level": "full_text",
                    }
                ],
                "report": "# Previous RAG Survey\nHistorical report content.",
                "distance": 0.1,
            }
        ],
        "allowed_actions": ["approve", "reject"],
    }

    app.run(timeout=20)
    button_labels = [button.label for button in app.button]
    markdown_values = [markdown.value for markdown in app.markdown]
    expander_labels = [expander.label for expander in app.expander]

    assert not app.exception
    assert "确认历史记录并继续检索" in button_labels
    assert "忽略历史记录并继续检索" in button_labels
    assert "上次使用的论文（1 篇）" in expander_labels
    assert "上次综述报告" in expander_labels
    assert any("Previous RAG Survey" in value for value in markdown_values)
    assert any("RAG Evaluation Benchmark" in str(dataframe.value) for dataframe in app.dataframe)


def test_running_view_hides_start_controls_and_uses_running_status_for_memory_reuse():
    app = AppTest.from_file("frontend/streamlit_app.py")
    app.session_state["last_state"] = {
        "run_id": "memory-reuse-running-test",
        "active_agent": "query_planner_agent",
        "current_step": "memory_reuse_approved",
        "next_node": "query_planner_agent",
        "requires_user_action": False,
        "review_status": "memory_reuse_approved",
    }

    app.run(timeout=20)

    assert not app.exception
    assert all(text_input.label != "研究主题" for text_input in app.text_input)
    assert all(toggle.label != "启用 Zotero MCP" for toggle in app.toggle)
    assert "开始运行" not in [button.label for button in app.button]
    assert app.metric[3].value == "正在运行"
    assert any("工作流正在运行" in info.value for info in app.info)
    assert not any("你的操作已保存" in success.value for success in app.success)


def test_frontend_displays_node_timing_summary_and_details():
    app = AppTest.from_file("frontend/streamlit_app.py")
    app.session_state["last_state"] = {
        "run_id": "frontend-timing-test",
        "active_agent": "writer_agent",
        "current_step": "writing",
        "next_node": "human_review",
        "node_timings": [
            {
                "sequence": 1,
                "run_id": "frontend-timing-test",
                "node": "query_planner_agent",
                "current_step": "query_planning",
                "started_at": "2026-06-29T10:00:00.000+08:00",
                "finished_at": "2026-06-29T10:00:01.200+08:00",
                "duration_ms": 1200,
                "status": "success",
            },
            {
                "sequence": 2,
                "run_id": "frontend-timing-test",
                "node": "writer_agent",
                "current_step": "writing",
                "started_at": "2026-06-29T10:00:02.000+08:00",
                "finished_at": "2026-06-29T10:00:04.500+08:00",
                "duration_ms": 2500,
                "status": "success",
            },
        ],
    }

    app.run(timeout=20)
    metrics = {metric.label: metric.value for metric in app.metric}

    assert not app.exception
    assert metrics["已执行节点"] == "2"
    assert metrics["节点累计耗时"] == "3.70 s"
    assert metrics["最慢节点"] == "Writer Agent：生成综述草稿"
    assert any("writer_agent" in str(dataframe.value) for dataframe in app.dataframe)


def test_critic_state_does_not_treat_outline_review_text_as_paper():
    app = AppTest.from_file("frontend/streamlit_app.py")
    app.session_state["last_state"] = {
        "run_id": "critic-string-review-test",
        "active_agent": "writer_agent",
        "current_step": "writing",
        "next_node": "end",
        "requires_user_action": True,
        "review_type": "draft_outline",
        "review_items": ["# 综述大纲\n## 研究背景"],
        "selected_papers": [
            {
                "paper_id": "paper-001",
                "title": "RAG Evaluation Study",
                "authors": ["Alice"],
                "year": 2025,
                "source": "arxiv",
                "evidence_level": "full_text",
            }
        ],
        "draft_report": "# 草稿",
        "reflection_result": {
            "pass": False,
            "error_type": "insufficient_depth",
        },
    }

    app.run(timeout=20)

    assert not app.exception
    assert any("RAG Evaluation Study" in str(dataframe.value) for dataframe in app.dataframe)
    subheaders = [subheader.value for subheader in app.subheader]
    expander_labels = [expander.label for expander in app.expander]
    assert "Critic 校验结果" not in subheaders
    assert "历史 Critic 校验（1 次）" in expander_labels
