from app.graph.state import AgentState


DEFAULT_TEXT = "未提供"
ABSTRACT_ONLY_ROLE = "用于趋势分析或主题归类，不用于深度实验评价"


def _paper_lookup(selected_papers: list[dict]) -> dict[str, dict]:
    return {paper.get("paper_id", ""): paper for paper in selected_papers}


def _note_value(note: dict, key: str) -> str:
    value = note.get(key)
    if value in (None, "", []):
        return DEFAULT_TEXT
    if isinstance(value, list):
        return "；".join(str(item) for item in value) or DEFAULT_TEXT
    return str(value)


def build_literature_matrix(state: AgentState) -> AgentState:
    evidence_levels = state.get("evidence_levels", {})
    selected_lookup = _paper_lookup(state.get("selected_papers", []))
    paper_notes = state.get("paper_notes", {})
    if isinstance(paper_notes, list):
        iterable_notes = paper_notes
    else:
        iterable_notes = list(paper_notes.values())

    matrix: list[dict] = []
    metadata_only_papers: list[dict] = list(state.get("metadata_only_papers", []))
    for note in iterable_notes:
        paper_id = note.get("paper_id", "")
        level = evidence_levels.get(paper_id, note.get("evidence_level", "metadata_only"))
        paper = selected_lookup.get(paper_id, {})
        if level == "metadata_only":
            metadata_only_papers.append(paper or note)
            continue

        role = (
            ABSTRACT_ONLY_ROLE
            if level == "abstract_only"
            else "重点精读论文，可用于方法、实验和结论分析"
        )
        matrix.append(
            {
                "paper_id": paper_id,
                "title": paper.get("title") or note.get("title") or DEFAULT_TEXT,
                "year": paper.get("year") or DEFAULT_TEXT,
                "source": paper.get("source") or DEFAULT_TEXT,
                "evidence_level": level,
                "task": _note_value(note, "research_problem"),
                "method": _note_value(note, "method"),
                "dataset": _note_value(note, "dataset"),
                "metrics": _note_value(note, "metrics"),
                "findings": _note_value(note, "main_findings"),
                "limitations": _note_value(note, "limitations"),
                "role_in_survey": role,
            }
        )

    return {
        "literature_matrix": matrix,
        "metadata_only_papers": metadata_only_papers,
        "current_step": "literature_matrix",
        "active_agent": "literature_matrix_node",
        "next_node": "evidence_synthesis",
    }
