from pathlib import Path

import fitz

from app.cache.cache_keys import parsed_text_cache_key, pdf_source_fingerprint
from app.cache.sqlite_cache import get_cache, set_cache
from app.tools.schemas import ToolResult


def parse_pdf_text(
    pdf_path: str,
    paper_id: str | None = None,
    use_cache: bool = True,
) -> ToolResult:
    path = Path(pdf_path)
    if not path.exists():
        return ToolResult(
            tool_name="pdf_parse_tool",
            status="failed",
            result={},
            error=f"PDF 文件不存在：{pdf_path}",
            metadata={"error_type": "file_not_found"},
        )

    cache_key = parsed_text_cache_key(
        paper_id or str(path.resolve()),
        pdf_source_fingerprint(path),
    )
    if use_cache:
        cached = get_cache(cache_key)
        if isinstance(cached, dict):
            return ToolResult(
                tool_name="pdf_parse_tool",
                status="success",
                result=cached,
                metadata={
                    "page_count": len(cached.get("pages", [])),
                    "sqlite_cache_hit": True,
                },
            )

    try:
        pages: list[dict] = []
        with fitz.open(path) as document:
            for page_index, page in enumerate(document, start=1):
                pages.append(
                    {
                        "page": page_index,
                        "text": page.get_text("text").strip(),
                    }
                )
            metadata = dict(document.metadata or {})
    except Exception as exc:
        return ToolResult(
            tool_name="pdf_parse_tool",
            status="failed",
            result={},
            error=f"PDF 解析失败：{exc}",
            metadata={"error_type": "parse_error"},
        )

    result = {
        "path": str(path),
        "pages": pages,
        "text": "\n\n".join(page["text"] for page in pages if page["text"]),
        "metadata": metadata,
    }
    if use_cache:
        set_cache(cache_key, "parsed_text", result)
    return ToolResult(
        tool_name="pdf_parse_tool",
        status="success",
        result=result,
        metadata={"page_count": len(pages), "sqlite_cache_hit": False},
    )
