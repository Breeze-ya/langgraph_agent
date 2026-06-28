from app.graph.workflow import run_workflow


DEFAULT_TOPIC = "RAG evaluation"


def _print_list(title: str, items: list[str]) -> None:
    print(f"\n{title}：")
    for index, item in enumerate(items, start=1):
        print(f"{index}. {item}")


def _print_papers(papers: list[dict]) -> None:
    print("\n初步论文列表：")
    for index, paper in enumerate(papers, start=1):
        evidence = paper.get("evidence_level", "unknown")
        print(f"{index}. {paper.get('title', 'Untitled')} [{evidence}]")


def _print_literature_matrix(matrix: list[dict]) -> None:
    if not matrix:
        return
    print("\n文献矩阵摘要：")
    for index, row in enumerate(matrix, start=1):
        print(
            f"{index}. {row.get('title', 'Untitled')} | "
            f"{row.get('evidence_level', 'unknown')} | "
            f"{row.get('role_in_survey', '未提供')}"
        )


def main() -> None:
    state = run_workflow(DEFAULT_TOPIC)

    print(f"研究主题：{state.get('research_topic', DEFAULT_TOPIC)}")
    if state.get("run_id"):
        print(f"运行记录 ID：{state['run_id']}")

    if state.get("config_required"):
        print("\n需要补充配置：")
        print(state.get("config_message", "缺少外部配置，请配置后继续。"))
        print(f"恢复节点：{state.get('resume_node', '-')}")
        return

    _print_list("检索计划", state.get("search_plan", []))

    print("\n检索式：")
    for query in state.get("search_queries", []):
        print(f"- {query}")

    _print_papers(state.get("selected_papers", []))
    _print_literature_matrix(state.get("literature_matrix", []))

    if state.get("requires_user_action") and state.get("review_type"):
        print("\n等待人工审核：")
        print(f"审核类型：{state.get('review_type')}")
        print(state.get("review_message", "请确认当前结果后继续。"))
        print(f"可选操作：{', '.join(state.get('allowed_actions', []))}")

    if state.get("draft_outline"):
        print("\n综述大纲：")
        print(state["draft_outline"])

    if state.get("reflection_result"):
        print("\nCritic 校验：")
        print(state["reflection_result"])

    if state.get("final_report"):
        print("\n最终报告：")
        print(state["final_report"])


if __name__ == "__main__":
    main()
