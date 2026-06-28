from pathlib import Path

import fitz

from app.tools.schemas import ToolResult


def parse_pdf_text(pdf_path: str) -> ToolResult:
    path = Path(pdf_path)
    if not path.exists():
        return ToolResult(
            tool_name="pdf_parse_tool",
            status="failed",
            result={},
            error=f"PDF 文件不存在：{pdf_path}",
            metadata={"error_type": "file_not_found"},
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

    return ToolResult(
        tool_name="pdf_parse_tool",
        status="success",
        result={
            "path": str(path),
            "pages": pages,
            "text": "\n\n".join(page["text"] for page in pages if page["text"]),
            "metadata": metadata,
        },
        metadata={"page_count": len(pages)},
    )
