import json
import math
from copy import deepcopy
from typing import Any

from app.graph.state import AgentState
from app.memory.summarizer import summarize_paper_text


PAPER_TEXT_LIMIT = 20_000
RAW_TEXT_KEEP_CHARS = 4_000
RECENT_MESSAGES_KEEP = 8
TOOL_RESULTS_LIMIT = 30
RECENT_TOOL_RESULTS_KEEP = 10

PROTECTED_STATE_FIELDS = {
    "selected_papers",
    "evidence_levels",
    "reading_notes",
    "literature_matrix",
    "draft_report",
    "human_feedback",
    "memory_context",
    "run_id",
    "checkpoint",
}


def compress_long_paper_texts(state: AgentState) -> dict:
    """Reading 后压缩长全文，同时保留论文元数据、摘要和关键页码片段。"""
    selected_papers = deepcopy(state.get("selected_papers", []))
    parsed_papers = dict(state.get("parsed_papers", {}))
    parsed_pages = deepcopy(state.get("parsed_paper_pages", {}))
    paper_notes = state.get("paper_notes", {})
    logs = list(state.get("context_compression_log", []))
    changed = False

    for paper in selected_papers:
        paper_id = str(paper.get("paper_id") or "")
        text_field, text = _paper_text(paper, parsed_papers.get(paper_id, ""))
        if len(text) <= PAPER_TEXT_LIMIT:
            continue
        note = paper_notes.get(paper_id, {}) if isinstance(paper_notes, dict) else {}
        summary_result = summarize_paper_text(
            {
                **paper,
                **note,
                "full_text": text,
                "pages": parsed_pages.get(paper_id, []),
            },
            research_topic=state.get("research_topic", ""),
        )
        key_passages = summary_result.get("key_passages", [])
        shortened = _shortened_text(text, key_passages)
        if text_field in {"raw_text", "full_text", "parsed_text"}:
            paper[text_field] = shortened
        paper.update(
            {
                "text_summary": summary_result.get("text_summary", {}),
                "key_passages": key_passages,
                "text_compressed": True,
                "original_text_chars": len(text),
            }
        )
        if paper_id in parsed_papers:
            parsed_papers[paper_id] = shortened
        if paper_id in parsed_pages:
            parsed_pages[paper_id] = [
                {
                    "page": item.get("page"),
                    "text": item.get("content", ""),
                    "section": item.get("section", ""),
                }
                for item in key_passages
                if item.get("content")
            ]
        logs.append(
            _compression_log(
                "after_reading",
                "compress_long_paper_texts",
                {"paper_id": paper_id, "paper_text_chars": len(text)},
                {"paper_id": paper_id, "paper_text_chars": len(shortened)},
                estimated_tokens_before=_estimate_tokens(text),
                estimated_tokens_after=_estimate_tokens(shortened),
            )
        )
        changed = True

    if not changed:
        return {}
    return {
        "selected_papers": selected_papers,
        "parsed_papers": parsed_papers,
        "parsed_paper_pages": parsed_pages,
        "context_compression_log": logs,
    }


def compress_before_writer(state: AgentState) -> dict:
    """Writer 前仅裁剪消息与工具结果，不修改研究核心字段。"""
    working = dict(state)
    patch: dict[str, Any] = {}
    message_patch = summarize_old_messages(working)
    if message_patch:
        patch.update(message_patch)
        working.update(message_patch)
    tool_patch = trim_tool_results(working)
    if tool_patch:
        patch.update(tool_patch)
    return preserve_protected_fields(state, patch)


def summarize_old_messages(state: AgentState) -> dict:
    messages = list(state.get("messages", []))
    if len(messages) <= RECENT_MESSAGES_KEEP:
        return {}
    old_messages = messages[:-RECENT_MESSAGES_KEEP]
    recent_messages = messages[-RECENT_MESSAGES_KEEP:]
    summary = _as_structured_summary(state.get("conversation_summary"), state)
    archived = list(summary.get("archived_messages", []))
    archived.extend(_message_digest(message) for message in old_messages)
    summary["archived_messages"] = archived[-30:]
    logs = list(state.get("context_compression_log", []))
    logs.append(
        _compression_log(
            "before_writer",
            "summarize_old_messages",
            {"messages_count": len(messages)},
            {"messages_count": len(recent_messages)},
            estimated_tokens_before=_estimate_tokens(messages),
            estimated_tokens_after=_estimate_tokens(
                {"messages": recent_messages, "conversation_summary": summary}
            ),
        )
    )
    return {
        "messages": recent_messages,
        "conversation_summary": summary,
        "context_compression_log": logs,
    }


def trim_tool_results(state: AgentState) -> dict:
    field_name = "tool_results" if "tool_results" in state else "tool_outputs"
    results = list(state.get(field_name, []))
    if len(results) <= TOOL_RESULTS_LIMIT:
        return {}
    recent = results[-RECENT_TOOL_RESULTS_KEEP:]
    critical = [item for item in results[:-RECENT_TOOL_RESULTS_KEEP] if _is_critical_tool_result(item)]
    retained = _deduplicate_results([*critical[-10:], *recent])
    logs = list(state.get("context_compression_log", []))
    logs.append(
        _compression_log(
            "before_writer",
            "trim_tool_results",
            {"tool_results_count": len(results)},
            {"tool_results_count": len(retained)},
            estimated_tokens_before=_estimate_tokens(results),
            estimated_tokens_after=_estimate_tokens(retained),
        )
    )
    patch = {field_name: retained, "context_compression_log": logs}
    if field_name == "tool_outputs":
        patch["tool_results"] = retained
    return patch


def preserve_protected_fields(original_state: dict, patch: dict) -> dict:
    safe_patch = dict(patch)
    for field in PROTECTED_STATE_FIELDS:
        if field in safe_patch:
            safe_patch[field] = deepcopy(original_state.get(field))
    return safe_patch


def _paper_text(paper: dict, parsed_text: str) -> tuple[str, str]:
    for field in ("raw_text", "full_text", "parsed_text"):
        value = paper.get(field)
        if value:
            return field, str(value)
    return "parsed_papers", str(parsed_text or "")


def _shortened_text(text: str, key_passages: list[dict]) -> str:
    pieces = [" ".join(text[:1500].split())]
    pieces.extend(str(item.get("content") or "") for item in key_passages)
    combined = "\n\n".join(piece for piece in pieces if piece)
    return combined[:RAW_TEXT_KEEP_CHARS]


def _as_structured_summary(value, state: dict) -> dict:
    if isinstance(value, dict):
        return deepcopy(value)
    summary = {
        "research_topic": state.get("research_topic", ""),
        "search_queries": list(state.get("search_queries", [])),
        "selected_papers_overview": [],
        "evidence_levels_overview": dict(state.get("evidence_levels", {})),
        "user_feedback_summary": state.get("human_feedback", ""),
        "completed_steps": [],
        "unfinished_tasks": [],
        "important_constraints": [],
    }
    if value:
        summary["legacy_summary"] = str(value)
    return summary


def _message_digest(message: Any) -> dict:
    if not isinstance(message, dict):
        return {"role": "unknown", "content": str(message)[:500]}
    return {
        "role": message.get("role", "unknown"),
        "name": message.get("name", ""),
        "content": str(message.get("content", ""))[:500],
    }


def _is_critical_tool_result(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    status = str(item.get("status") or "")
    metadata = item.get("metadata") or {}
    return status == "success" or bool(item.get("error")) or bool(metadata.get("error_type"))


def _deduplicate_results(results: list[Any]) -> list[Any]:
    unique = []
    seen = set()
    for item in results:
        key = json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)
        if key not in seen:
            unique.append(item)
            seen.add(key)
    return unique


def _compression_log(
    stage: str,
    action: str,
    before: dict,
    after: dict,
    estimated_tokens_before: int | None = None,
    estimated_tokens_after: int | None = None,
) -> dict:
    result = {
        "stage": stage,
        "action": action,
        "before": before,
        "after": after,
        "protected_fields_preserved": True,
    }
    if estimated_tokens_before is not None and estimated_tokens_after is not None:
        result.update(
            {
                "estimated_tokens_before": estimated_tokens_before,
                "estimated_tokens_after": estimated_tokens_after,
            }
        )
    return result


def _estimate_tokens(value: Any) -> int:
    text = value if isinstance(value, str) else json.dumps(
        value,
        ensure_ascii=False,
        default=str,
    )
    return max(1, math.ceil(len(text) / 4))
