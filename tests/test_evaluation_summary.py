from frontend.evaluation_summary import build_task_statistics


def test_task_statistics_are_compact_and_business_facing():
    state = {
        "paper_candidates": [
            {"paper_id": "p1"},
            {"paper_id": "p1"},
            {"paper_id": "p2"},
        ],
        "ranked_papers": [{"paper_id": "p1"}, {"paper_id": "p2"}],
        "selected_papers": [
            {"paper_id": "p1", "evidence_level": "full_text"},
            {"paper_id": "p2", "evidence_level": "abstract_only"},
        ],
        "evidence_levels": {"p1": "full_text", "p2": "abstract_only"},
        "tool_outputs": [
            {"metadata": {"cache_hit": True}},
            {"metadata": {"sqlite_cache_hit": False}},
            {"metadata": {"unrelated": True}},
        ],
        "context_compression_log": [
            {"estimated_tokens_before": 1000, "estimated_tokens_after": 570}
        ],
    }
    evaluation_result = {
        "metrics": [{"key": "matrix_citation_coverage", "score": 87.0}]
    }

    rows = build_task_statistics(state, evaluation_result)
    values = {row["统计项"]: row["结果"] for row in rows}

    assert values == {
        "本次任务共检索论文": "3 篇",
        "去重后": "2 篇",
        "筛选核心论文": "2 篇",
        "全文可用论文": "1 篇",
        "缓存命中率": "50%",
        "上下文压缩减少": "约 43% Token",
        "最终报告引用覆盖率": "87%",
    }


def test_task_statistics_do_not_invent_missing_percentages():
    rows = build_task_statistics({}, {"metrics": []})
    values = {row["统计项"]: row["结果"] for row in rows}

    assert values["缓存命中率"] == "暂无数据"
    assert values["上下文压缩减少"] == "暂无数据"
    assert values["最终报告引用覆盖率"] == "暂无数据"
