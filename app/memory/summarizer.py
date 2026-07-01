import re
from typing import Any

from app.cache.cache_keys import structured_summary_cache_key
from app.cache.sqlite_cache import get_cache, set_cache


SUMMARY_MODEL_NAME = "deterministic-structured-v1"
PASSAGE_CHARS = 1200

PASSAGE_SPECS = (
    ("Introduction", ("introduction", "background", "motivation", "研究背景", "研究问题"), "用于说明研究背景"),
    ("Method", ("method", "approach", "architecture", "方法", "模型", "框架"), "用于说明方法"),
    ("Experiment", ("experiment", "dataset", "metric", "result", "实验", "数据集", "指标", "结果"), "用于支撑实验对比"),
    ("Conclusion", ("conclusion", "limitation", "future", "结论", "局限", "未来"), "用于支撑综述结论"),
)


def summarize_paper_text(paper: dict, research_topic: str = "") -> dict:
    """生成可缓存的结构化论文摘要和关键原文片段。"""
    paper_id = str(paper.get("paper_id") or paper.get("doi") or paper.get("title") or "unknown")
    cache_key = structured_summary_cache_key(paper_id, SUMMARY_MODEL_NAME)
    cached = get_cache(cache_key)
    if isinstance(cached, dict):
        return {**cached, "cache_hit": True}

    text = str(
        paper.get("raw_text")
        or paper.get("full_text")
        or paper.get("parsed_text")
        or paper.get("text")
        or ""
    )
    pages = paper.get("pages") or []
    key_passages = _key_passages(text, pages)
    summary = {
        "text_summary": {
            "paper_id": paper_id,
            "title": str(paper.get("title") or "Untitled"),
            "research_problem": _field_or_extract(paper, "research_problem", text, ("problem", "challenge", "研究问题")),
            "method": _field_or_extract(paper, "method", text, ("method", "approach", "方法", "模型")),
            "dataset": _field_or_extract(paper, "dataset", text, ("dataset", "data set", "数据集")),
            "experiment": _field_or_extract(paper, "experiment", text, ("experiment", "evaluation", "实验", "评估")),
            "main_findings": _field_or_extract(paper, "main_findings", text, ("result", "finding", "conclusion", "结果", "发现", "结论")),
            "limitations": _field_or_extract(paper, "limitations", text, ("limitation", "future work", "局限", "不足")),
            "relevance_to_topic": _relevance_text(research_topic, paper, text),
        },
        "key_passages": key_passages,
        "cache_hit": False,
    }
    set_cache(cache_key, "structured_summary", summary)
    return summary


def _key_passages(text: str, pages: list[dict]) -> list[dict[str, Any]]:
    sources = [
        {"page": page.get("page"), "text": str(page.get("text") or "")}
        for page in pages
        if page.get("text")
    ] or [{"page": None, "text": text}]
    passages = []
    seen = set()
    for section, keywords, reason in PASSAGE_SPECS:
        passage = _best_passage(sources, keywords)
        content = passage.get("content", "")
        if not content or content in seen:
            continue
        seen.add(content)
        passages.append(
            {
                "section": section,
                "page": passage.get("page"),
                "content": content,
                "reason": reason,
            }
        )
    if not passages and text:
        passages.append(
            {
                "section": "Overview",
                "page": None,
                "content": " ".join(text[:PASSAGE_CHARS].split()),
                "reason": "保留论文概览",
            }
        )
    return passages


def _best_passage(sources: list[dict], keywords: tuple[str, ...]) -> dict:
    candidates = []
    for source in sources:
        for chunk in _chunks(source["text"]):
            lowered = chunk.lower()
            score = sum(1 for keyword in keywords if keyword.lower() in lowered)
            if score:
                candidates.append((score, source.get("page"), chunk))
    if not candidates:
        return {}
    _, page, content = max(candidates, key=lambda item: (item[0], len(item[2])))
    return {"page": page, "content": content[:PASSAGE_CHARS]}


def _chunks(text: str) -> list[str]:
    paragraphs = [" ".join(value.split()) for value in re.split(r"\n\s*\n|(?<=[。！？.!?])\s+", text)]
    return [value for value in paragraphs if len(value) >= 40]


def _field_or_extract(paper: dict, field: str, text: str, keywords: tuple[str, ...]) -> str:
    value = paper.get(field)
    if value not in (None, "", [], "未提供"):
        return "；".join(map(str, value)) if isinstance(value, list) else str(value)
    passage = _best_passage([{"page": None, "text": text}], keywords)
    return passage.get("content", "未提供")[:500]


def _relevance_text(topic: str, paper: dict, text: str) -> str:
    if not topic:
        return "未提供"
    terms = [term.lower() for term in re.findall(r"[\w\u4e00-\u9fff]+", topic) if len(term) > 1]
    haystack = f"{paper.get('title', '')} {paper.get('abstract', '')} {text[:5000]}".lower()
    matched = [term for term in terms if term in haystack]
    return f"与主题相关的匹配词：{', '.join(matched)}" if matched else "未发现直接词面匹配，需结合阅读笔记判断"
