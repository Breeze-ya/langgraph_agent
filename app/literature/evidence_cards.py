import re
from collections import Counter
from hashlib import sha1
from typing import Any

from app.graph.state import AgentState


MAX_SNIPPET_CHARS = 900
MAX_CARDS_PER_PAPER = 8

SECTION_SPECS = (
    {
        "section": "研究背景",
        "focus": "研究问题、研究动机与领域背景",
        "note_fields": ("research_problem", "main_findings"),
        "keywords": ("background", "motivation", "problem", "challenge", "研究", "问题", "背景", "挑战"),
    },
    {
        "section": "研究方向分类",
        "focus": "研究任务、技术路线与方向归类",
        "note_fields": ("research_problem", "method"),
        "keywords": ("task", "method", "approach", "framework", "任务", "方法", "模型", "框架"),
    },
    {
        "section": "代表性论文分析",
        "focus": "代表性方法、实验设置和主要发现",
        "note_fields": ("method", "dataset", "metrics", "main_findings"),
        "keywords": ("method", "dataset", "experiment", "result", "方法", "数据集", "实验", "结果"),
    },
    {
        "section": "方法对比",
        "focus": "方法、数据集、指标和结果的可比差异",
        "note_fields": ("method", "dataset", "metrics", "main_findings"),
        "keywords": ("compare", "baseline", "metric", "performance", "比较", "基线", "指标", "性能"),
    },
    {
        "section": "研究不足",
        "focus": "论文局限、适用边界和证据缺口",
        "note_fields": ("limitations",),
        "keywords": ("limitation", "future work", "however", "不足", "局限", "限制", "未来工作"),
    },
    {
        "section": "发展趋势",
        "focus": "由现有结论和局限推导出的研究趋势",
        "note_fields": ("main_findings", "limitations"),
        "keywords": ("future", "direction", "potential", "趋势", "未来", "方向", "潜力"),
    },
)


def build_evidence_cards(state: AgentState) -> list[dict[str, Any]]:
    """从已解析全文和摘要中构造可回溯到页码的写作证据卡。"""
    papers = {
        str(paper.get("paper_id") or ""): paper
        for paper in state.get("selected_papers", [])
        if paper.get("paper_id")
    }
    notes = state.get("paper_notes", {})
    pages_by_paper = state.get("parsed_paper_pages", {})
    parsed_papers = state.get("parsed_papers", {})
    levels = state.get("evidence_levels", {})
    cards: list[dict[str, Any]] = []

    for paper_id, paper in papers.items():
        level = levels.get(paper_id, paper.get("evidence_level", "metadata_only"))
        if level == "metadata_only":
            continue
        note = notes.get(paper_id, {}) if isinstance(notes, dict) else {}
        sources = _paper_sources(
            paper,
            pages_by_paper.get(paper_id, []),
            parsed_papers.get(paper_id, ""),
            level,
        )
        if not sources:
            continue

        candidates = []
        for spec in SECTION_SPECS:
            query = _section_query(spec, note)
            for source in sources:
                score = _relevance_score(source["text"], query, spec["keywords"])
                if score > 0:
                    candidates.append((score, spec["section"], source))

        selected = _select_diverse_candidates(candidates, sources)
        for index, (score, section, source) in enumerate(selected, start=1):
            cards.append(
                {
                    "evidence_id": _evidence_id(paper_id, source.get("page"), index, source["text"]),
                    "paper_id": paper_id,
                    "title": paper.get("title", "Untitled"),
                    "evidence_level": level,
                    "page": source.get("page"),
                    "section": section,
                    "snippet": source["text"],
                    "relevance_score": round(score, 4),
                }
            )
    return cards


def build_section_evidence(
    state: AgentState,
    evidence_cards: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """按综述章节组织论文结论与原文片段，供 Writer 定向取证。"""
    cards = evidence_cards if evidence_cards is not None else state.get("evidence_cards", [])
    matrix = state.get("literature_matrix", [])
    sections: list[dict[str, Any]] = []
    for spec in SECTION_SPECS:
        section_cards = [card for card in cards if card.get("section") == spec["section"]]
        section_cards = sorted(
            section_cards,
            key=lambda item: (-float(item.get("relevance_score", 0)), str(item.get("paper_id", ""))),
        )[:12]
        matrix_claims = _matrix_claims(matrix, spec["note_fields"])
        sections.append(
            {
                "section": spec["section"],
                "focus": spec["focus"],
                "matrix_claims": matrix_claims,
                "evidence_cards": section_cards,
                "paper_ids": _unique(card.get("paper_id") for card in section_cards),
            }
        )
    return sections


def build_evidence_state(state: AgentState) -> AgentState:
    cards = build_evidence_cards(state)
    sections = build_section_evidence(state, cards)
    return {
        "evidence_cards": cards,
        "section_evidence": sections,
        "current_step": "evidence_synthesis",
        "active_agent": "evidence_synthesis_node",
        "next_node": "writer_agent",
    }


def _paper_sources(
    paper: dict,
    pages: list[dict],
    parsed_text: str,
    level: str,
) -> list[dict[str, Any]]:
    if level == "abstract_only":
        abstract = str(paper.get("abstract") or "").strip()
        return [{"page": None, "text": abstract[:MAX_SNIPPET_CHARS]}] if abstract else []

    sources: list[dict[str, Any]] = []
    for page in pages:
        for chunk in _split_text(str(page.get("text") or "")):
            sources.append({"page": page.get("page"), "text": chunk})
    if not sources and parsed_text:
        sources.extend({"page": None, "text": chunk} for chunk in _split_text(parsed_text))
    return sources


def _split_text(text: str) -> list[str]:
    paragraphs = [" ".join(item.split()) for item in re.split(r"\n\s*\n|(?<=[。！？.!?])\s+", text)]
    chunks: list[str] = []
    buffer = ""
    for paragraph in paragraphs:
        if not paragraph:
            continue
        if len(buffer) + len(paragraph) + 1 <= MAX_SNIPPET_CHARS:
            buffer = f"{buffer} {paragraph}".strip()
            continue
        if buffer:
            chunks.append(buffer)
        buffer = paragraph[:MAX_SNIPPET_CHARS]
    if buffer:
        chunks.append(buffer)
    return chunks


def _section_query(spec: dict, note: dict) -> str:
    values = [str(note.get(field) or "") for field in spec["note_fields"]]
    return " ".join([*spec["keywords"], *values])


def _relevance_score(text: str, query: str, keywords: tuple[str, ...]) -> float:
    text_tokens = Counter(_tokens(text))
    query_tokens = set(_tokens(query))
    if not text_tokens or not query_tokens:
        return 0.0
    overlap = sum(min(text_tokens[token], 2) for token in query_tokens if token in text_tokens)
    keyword_hits = sum(1 for keyword in keywords if keyword.lower() in text.lower())
    return overlap / max(len(query_tokens), 1) + keyword_hits * 0.35


def _tokens(text: str) -> list[str]:
    latin = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", text.lower())
    chinese = re.findall(r"[\u4e00-\u9fff]{2,}", text)
    return latin + chinese


def _select_diverse_candidates(candidates: list[tuple], sources: list[dict]) -> list[tuple]:
    selected: list[tuple] = []
    seen: set[tuple] = set()
    section_counts: Counter = Counter()
    for score, section, source in sorted(candidates, key=lambda item: item[0], reverse=True):
        key = (section, source.get("page"), source["text"])
        if key in seen or section_counts[section] >= 2:
            continue
        selected.append((score, section, source))
        seen.add(key)
        section_counts[section] += 1
        if len(selected) >= MAX_CARDS_PER_PAPER:
            break
    if not selected and sources:
        selected.append((0.01, "研究背景", sources[0]))
    return selected


def _matrix_claims(matrix: list[dict], fields: tuple[str, ...]) -> list[dict]:
    claims = []
    for row in matrix:
        values = {field: row.get(_matrix_field(field), "未提供") for field in fields}
        if any(value not in (None, "", "未提供", "摘要未提供") for value in values.values()):
            claims.append(
                {
                    "paper_id": row.get("paper_id"),
                    "evidence_level": row.get("evidence_level"),
                    **values,
                }
            )
    return claims


def _matrix_field(note_field: str) -> str:
    return {
        "research_problem": "task",
        "main_findings": "findings",
    }.get(note_field, note_field)


def _evidence_id(paper_id: str, page: Any, index: int, text: str) -> str:
    digest = sha1(f"{paper_id}|{page}|{text}".encode("utf-8")).hexdigest()[:10]
    return f"ev_{digest}_{index}"


def _unique(values) -> list[str]:
    result = []
    for value in values:
        if value and value not in result:
            result.append(value)
    return result
