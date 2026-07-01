import re


DEFAULT_REPORT_FILENAME = "论文综述报告.md"


def build_markdown_export(state: dict) -> tuple[bytes, str]:
    """生成可供 Streamlit 下载的 UTF-8 Markdown 内容与安全文件名。"""
    report = str(state.get("final_report") or "")
    topic = _safe_filename(str(state.get("research_topic") or ""))
    filename = f"{topic}_综述报告.md" if topic else DEFAULT_REPORT_FILENAME
    return report.encode("utf-8"), filename


def _safe_filename(value: str, max_length: int = 80) -> str:
    normalized = re.sub(r'[<>:"/\\|?*：／＼｜？＊\x00-\x1f]', "_", value)
    normalized = re.sub(r"_+", "_", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip(" ._")
    return normalized[:max_length].rstrip(" ._")
