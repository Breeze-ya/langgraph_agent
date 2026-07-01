import json
import re
from typing import Any

from app.tools.schemas import Paper


CHILD_ITEM_TYPES = {"annotation", "attachment", "note"}
ITEM_KEY_PATTERN = re.compile(r"\*\*Item Key:\*\*\s*([A-Z0-9]{8})", re.IGNORECASE)


def extract_mcp_text(content: Any) -> str:
    if hasattr(content, "model_dump"):
        return extract_mcp_text(content.model_dump(mode="python"))
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [extract_mcp_text(item) for item in content]
        return "\n".join(part for part in parts if part)
    if isinstance(content, dict):
        if content.get("type") == "text" and isinstance(content.get("text"), str):
            return content["text"]
        if isinstance(content.get("content"), (list, dict, str)):
            return extract_mcp_text(content["content"])
    return ""


def parse_search_papers(content: Any) -> list[Paper]:
    text = extract_mcp_text(content)
    papers: list[Paper] = []
    blocks = re.split(r"(?=^##\s+\d+\.)", text, flags=re.MULTILINE)
    for block in blocks:
        title_match = re.search(r"^##\s+\d+\.\s*(.+)$", block, re.MULTILINE)
        key_match = ITEM_KEY_PATTERN.search(block)
        type_match = re.search(r"\*\*Type:\*\*\s*([^\n]+)", block, re.IGNORECASE)
        item_type = type_match.group(1).strip().lower() if type_match else ""
        if not title_match or not key_match or item_type in CHILD_ITEM_TYPES:
            continue

        item_key = key_match.group(1).upper()
        title = title_match.group(1).strip()
        abstract = _markdown_field(block, "Abstract") or None
        authors_text = _markdown_field(block, "Authors")
        authors = [
            author.strip()
            for author in (authors_text or "").split(";")
            if author.strip() and author.strip().lower() != "no authors listed"
        ]
        papers.append(
            Paper(
                paper_id=f"zotero:{item_key}",
                title=title,
                authors=authors,
                year=_extract_year(_markdown_field(block, "Date")),
                abstract=abstract,
                source="zotero",
                url=f"zotero://select/library/items/{item_key}",
                zotero_item_key=item_key,
                local_library=True,
                fulltext_available=False,
                evidence_level="abstract_only" if abstract else "metadata_only",
            )
        )
    return papers


def parse_attachment_paths(content: Any) -> list[dict]:
    text = extract_mcp_text(content)
    attachments: list[dict] = []
    blocks = re.split(r"(?=^##\s+`)", text, flags=re.MULTILINE)
    for block in blocks:
        heading = re.search(r"^##\s+`([^`]+)`\s+\(([^)]+)\)", block, re.MULTILINE)
        path_match = re.search(r"^- Local path:\s+`([^`]+)`", block, re.MULTILINE)
        if not heading or not path_match or "(missing on disk)" in block:
            continue
        attachments.append(
            {
                "attachment_key": heading.group(1),
                "content_type": heading.group(2).strip().lower(),
                "path": path_match.group(1),
            }
        )
    return attachments


def extract_item_keys(content: Any) -> list[str]:
    text = extract_mcp_text(content)
    keys: list[str] = []
    blocks = re.split(r"(?=^##\s+\d+\.)", text, flags=re.MULTILINE)
    for block in blocks:
        type_match = re.search(r"\*\*Type:\*\*\s*([^\n]+)", block, re.IGNORECASE)
        item_type = type_match.group(1).strip().lower() if type_match else ""
        if item_type in CHILD_ITEM_TYPES:
            continue
        for match in ITEM_KEY_PATTERN.finditer(block):
            key = match.group(1).upper()
            if key not in keys:
                keys.append(key)
    return keys


def parse_metadata_content(content: Any) -> dict | None:
    text = extract_mcp_text(content).strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            payload = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return payload if isinstance(payload, dict) else None


def metadata_to_paper(payload: dict) -> Paper | None:
    data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
    item_type = str(data.get("itemType") or "").strip()
    title = str(data.get("title") or "").strip()
    item_key = str(data.get("key") or payload.get("key") or "").strip().upper()
    if not title or not item_key or item_type in CHILD_ITEM_TYPES:
        return None

    abstract = str(data.get("abstractNote") or "").strip() or None
    doi = _normalize_doi(data.get("DOI"))
    arxiv_id = _extract_arxiv_id(data)
    url = str(data.get("url") or "").strip() or f"zotero://select/library/items/{item_key}"
    creators = data.get("creators") if isinstance(data.get("creators"), list) else []

    meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
    return Paper(
        paper_id=f"zotero:{item_key}",
        title=title,
        authors=[name for creator in creators if (name := _creator_name(creator))],
        year=_extract_year(data.get("date") or meta.get("parsedDate")),
        abstract=abstract,
        doi=doi,
        arxiv_id=arxiv_id,
        source="zotero",
        url=url,
        zotero_item_key=item_key,
        citation_key=str(data.get("citationKey") or "").strip() or None,
        local_library=True,
        fulltext_available=False,
        evidence_level="abstract_only" if abstract else "metadata_only",
    )


def extract_fulltext(content: Any) -> str | None:
    text = extract_mcp_text(content).strip()
    marker = "## Full Text"
    if marker not in text:
        return None
    fulltext = text.split(marker, 1)[1].strip()
    return fulltext or None


def _markdown_field(block: str, name: str) -> str:
    match = re.search(
        rf"\*\*{re.escape(name)}:\*\*\s*(.*?)(?=\n\*\*[^\n]+?:\*\*|\Z)",
        block,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return " ".join(match.group(1).strip().split()) if match else ""


def _creator_name(creator: Any) -> str:
    if not isinstance(creator, dict):
        return ""
    literal_name = str(creator.get("name") or "").strip()
    if literal_name:
        return literal_name
    return " ".join(
        part
        for part in (
            str(creator.get("firstName") or "").strip(),
            str(creator.get("lastName") or "").strip(),
        )
        if part
    )


def _extract_year(value: Any) -> int | None:
    match = re.search(r"(?:19|20)\d{2}", str(value or ""))
    return int(match.group(0)) if match else None


def _normalize_doi(value: Any) -> str | None:
    doi = str(value or "").strip()
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE)
    return doi or None


def _extract_arxiv_id(data: dict) -> str | None:
    candidates = [
        data.get("archiveID"),
        data.get("extra"),
        data.get("DOI"),
        data.get("url"),
    ]
    for candidate in candidates:
        match = re.search(r"(?:arxiv[:./\s]*)?(\d{4}\.\d{4,5})(?:v\d+)?", str(candidate or ""), re.IGNORECASE)
        if match:
            return match.group(1)
    return None
