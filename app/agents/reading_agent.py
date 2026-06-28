from app.graph.state import AgentState
from app.llm.client import invoke_json
from app.prompts.reading_prompt import READING_SYSTEM_PROMPT, build_reading_prompt
from app.tools.config_check_tool import require_config


NOTE_FIELDS = [
    "research_problem",
    "method",
    "dataset",
    "metrics",
    "main_findings",
    "limitations",
]


def _call_llm_for_reading_notes(user_prompt: str) -> dict:
    return invoke_json(
        system_prompt=READING_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        temperature=0.1,
    )


def _paper_text_for_reading(
    paper: dict,
    parsed_papers: dict[str, str],
    abstract_summaries: dict[str, str],
) -> str:
    paper_id = paper.get("paper_id", "")
    return (
        parsed_papers.get(paper_id)
        or paper.get("parsed_text")
        or abstract_summaries.get(paper_id)
        or paper.get("abstract")
        or ""
    )


def _build_reading_inputs(state: AgentState) -> tuple[list[dict], list[str]]:
    inputs: list[dict] = []
    warnings: list[str] = []
    evidence_levels = state.get("evidence_levels", {})
    parsed_papers = state.get("parsed_papers", {})
    abstract_summaries = state.get("abstract_summaries", {})

    for paper in state.get("selected_papers", []):
        paper_id = paper.get("paper_id", "")
        level = evidence_levels.get(paper_id, paper.get("evidence_level"))
        if level == "metadata_only":
            continue
        text = _paper_text_for_reading(paper, parsed_papers, abstract_summaries)
        if not text:
            warnings.append(f"{paper_id} 缺少 parsed_text 和 abstract，已跳过。")
            continue
        inputs.append(
            {
                "paper_id": paper_id,
                "title": paper.get("title", "Untitled"),
                "year": paper.get("year"),
                "source": paper.get("source"),
                "evidence_level": level,
                "text": text[:12000],
            }
        )

    return inputs, warnings


def _sanitize_note(note: dict, allowed_levels: dict[str, str]) -> dict:
    paper_id = str(note.get("paper_id", ""))
    level = allowed_levels.get(paper_id, note.get("evidence_level", "abstract_only"))
    sanitized = {
        "paper_id": paper_id,
        "title": str(note.get("title") or "Untitled"),
        "evidence_level": level,
        "quotable_points": note.get("quotable_points") or [],
    }
    for field in NOTE_FIELDS:
        sanitized[field] = str(note.get(field) or "未提供")

    if level == "abstract_only":
        for field in ["dataset", "metrics", "limitations"]:
            sanitized[field] = "摘要未提供"

    if not isinstance(sanitized["quotable_points"], list):
        sanitized["quotable_points"] = [str(sanitized["quotable_points"])]
    return sanitized


def reading_agent_node(state: AgentState) -> AgentState:
    config_state = require_config(
        state=state,
        required_env_vars=["LLM_API_KEY"],
        current_node="reading_agent",
        resume_node="reading_agent",
    )
    if config_state.get("config_required"):
        return {
            **config_state,
            "paper_notes": {},
            "reading_notes": [],
            "config_message": (
                "Reading Agent 需要调用 LLM 生成阅读笔记，"
                "但当前未检测到 LLM_API_KEY。请在 .env 或系统环境变量中配置后继续。"
            ),
        }

    reading_inputs, warnings = _build_reading_inputs(state)
    if not reading_inputs:
        return {
            "paper_notes": {},
            "reading_notes": [],
            "reading_warnings": state.get("reading_warnings", []) + warnings,
            "current_step": "reading",
            "active_agent": "reading_agent",
            "next_node": "literature_matrix",
        }

    try:
        raw_notes = _call_llm_for_reading_notes(build_reading_prompt(reading_inputs))
    except Exception as exc:
        return {
            "current_step": "reading_failed",
            "active_agent": "reading_agent",
            "next_node": "final_report",
            "error": f"Reading Agent 调用 LLM 失败：{exc}",
        }

    allowed_levels = {
        item["paper_id"]: item["evidence_level"] for item in reading_inputs
    }
    notes = [
        _sanitize_note(note, allowed_levels)
        for note in raw_notes.get("paper_notes", [])
        if note.get("paper_id") in allowed_levels
    ]
    paper_notes = {note["paper_id"]: note for note in notes}
    return {
        "api_key_status": config_state.get("api_key_status", {}),
        "paper_notes": paper_notes,
        "reading_notes": notes,
        "reading_warnings": state.get("reading_warnings", []) + warnings,
        "current_step": "reading",
        "active_agent": "reading_agent",
        "next_node": "literature_matrix",
    }
