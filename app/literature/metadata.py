def build_paper_metadata_index(selected_papers: list[dict]) -> dict[str, dict]:
    return {paper.get("paper_id", ""): paper for paper in selected_papers}
