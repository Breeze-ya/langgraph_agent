from frontend.report_export import DEFAULT_REPORT_FILENAME, build_markdown_export


def test_markdown_export_preserves_chinese_and_citations():
    content, filename = build_markdown_export(
        {
            "research_topic": "燃气轮机：故障/诊断?",
            "final_report": "# 综述\n\n证据。[full_text: arxiv:1234.5678]",
        }
    )

    assert content.decode("utf-8") == "# 综述\n\n证据。[full_text: arxiv:1234.5678]"
    assert filename == "燃气轮机_故障_诊断_综述报告.md"
    assert not set('<>:"/\\|?*').intersection(filename)


def test_markdown_export_uses_default_filename_without_topic():
    content, filename = build_markdown_export({"final_report": "# Report"})

    assert content == b"# Report"
    assert filename == DEFAULT_REPORT_FILENAME
