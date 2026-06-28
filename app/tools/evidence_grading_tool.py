from app.tools.schemas import Paper


def decide_evidence_level(paper: dict) -> str:
    if paper.get("pdf_url") or paper.get("local_pdf_path") or paper.get("fulltext_available"):
        return "full_text"
    if paper.get("abstract"):
        return "abstract_only"
    return "metadata_only"


def grade_evidence(paper: Paper) -> Paper:
    level = decide_evidence_level(paper.model_dump())
    if level == "full_text":
        return paper.model_copy(
            update={"evidence_level": "full_text", "fulltext_available": True}
        )
    if level == "abstract_only":
        return paper.model_copy(update={"evidence_level": "abstract_only"})
    return paper.model_copy(update={"evidence_level": "metadata_only"})
