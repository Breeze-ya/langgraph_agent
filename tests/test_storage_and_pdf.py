from pathlib import Path

import fitz

from app.storage.sqlite_store import SQLiteStateStore
from app.tools.pdf_parse_tool import parse_pdf_text


def test_sqlite_state_store_saves_and_loads_state(tmp_path: Path):
    store = SQLiteStateStore(tmp_path / "state.db")
    run_id = store.save_run(
        {
            "research_topic": "RAG evaluation",
            "current_step": "final_report",
            "final_report": "# Report",
        }
    )

    loaded = store.load_run(run_id)
    runs = store.list_runs()

    assert loaded["research_topic"] == "RAG evaluation"
    assert loaded["final_report"] == "# Report"
    assert runs[0]["run_id"] == run_id


def test_pymupdf_parse_pdf_text(tmp_path: Path):
    pdf_path = tmp_path / "sample.pdf"
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "RAG evaluation PDF content")
    document.save(pdf_path)
    document.close()

    result = parse_pdf_text(str(pdf_path))

    assert result.status == "success"
    assert "RAG evaluation PDF content" in result.result["text"]
    assert result.metadata["page_count"] == 1
