from app.graph.state import AgentState


def decide_evidence_level(paper: dict) -> str:
    if paper.get("pdf_url") or paper.get("local_pdf_path") or paper.get("fulltext_available"):
        return "full_text"
    if paper.get("abstract"):
        return "abstract_only"
    return "metadata_only"


def apply_evidence_grading(state: AgentState) -> AgentState:
    selected_papers = []
    evidence_levels: dict[str, str] = {}
    metadata_only_papers: list[dict] = []

    for index, paper in enumerate(state.get("selected_papers", []), start=1):
        paper_id = paper.get("paper_id") or f"paper_{index:03d}"
        level = decide_evidence_level(paper)
        updated_paper = {**paper, "paper_id": paper_id, "evidence_level": level}
        selected_papers.append(updated_paper)
        evidence_levels[paper_id] = level
        if level == "metadata_only":
            metadata_only_papers.append(updated_paper)

    metadata_ratio = (
        len(metadata_only_papers) / len(selected_papers) if selected_papers else 0.0
    )
    warnings: list[str] = []
    if metadata_ratio > 0.5:
        warnings.append("metadata_only 论文比例过高，建议补充检索或上传 PDF。")

    return {
        "selected_papers": selected_papers,
        "evidence_levels": evidence_levels,
        "metadata_only_papers": metadata_only_papers,
        "reading_warnings": state.get("reading_warnings", []) + warnings,
        "current_step": "evidence_grading",
        "active_agent": "evidence_grading_node",
        "next_node": "reading_agent",
    }
