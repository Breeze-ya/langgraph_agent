from pathlib import Path

import fitz

from app.tools import remote_fulltext_tool
from app.graph.nodes import reading_node
from app.tools.remote_fulltext_tool import attach_remote_fulltexts


class FakeResponse:
    def __init__(self, payload: bytes):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self):
        return self.payload


def _pdf_bytes(text: str) -> bytes:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    payload = document.tobytes()
    document.close()
    return payload


def test_attach_remote_fulltexts_downloads_and_parses_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr(remote_fulltext_tool, "REMOTE_PDF_DIR", tmp_path)
    monkeypatch.setattr(
        remote_fulltext_tool,
        "urlopen",
        lambda request, timeout: FakeResponse(
            _pdf_bytes("Remote arXiv full text content.")
        ),
    )

    state = attach_remote_fulltexts(
        {
            "selected_papers": [
                {
                    "paper_id": "arxiv:2401.00001",
                    "title": "Remote Paper",
                    "source": "arxiv",
                    "abstract": "Abstract fallback.",
                    "pdf_url": "https://arxiv.org/pdf/2401.00001",
                    "evidence_level": "abstract_only",
                }
            ],
            "evidence_levels": {"arxiv:2401.00001": "abstract_only"},
        }
    )

    paper = state["selected_papers"][0]
    assert "Remote arXiv full text content." in state["parsed_papers"]["arxiv:2401.00001"]
    assert state["evidence_levels"]["arxiv:2401.00001"] == "full_text"
    assert paper["local_pdf_path"].endswith(".pdf")
    assert Path(paper["local_pdf_path"]).exists()


def test_attach_remote_fulltexts_requires_user_decision_when_pdf_url_is_not_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr(remote_fulltext_tool, "REMOTE_PDF_DIR", tmp_path)
    monkeypatch.setattr(
        remote_fulltext_tool,
        "urlopen",
        lambda request, timeout: FakeResponse(b"<html>not a pdf</html>"),
    )

    state = attach_remote_fulltexts(
        {
            "selected_papers": [
                {
                    "paper_id": "openalex:1",
                    "title": "OpenAlex Paper",
                    "source": "openalex",
                    "abstract": "Abstract fallback.",
                    "pdf_url": "https://example.org/landing-page",
                    "evidence_level": "abstract_only",
                    "fulltext_available": False,
                }
            ],
            "evidence_levels": {"openalex:1": "abstract_only"},
        }
    )

    paper = state["selected_papers"][0]
    assert state["parsed_papers"] == {}
    assert state["evidence_levels"]["openalex:1"] == "abstract_only"
    assert paper["evidence_level"] == "abstract_only"
    assert paper["fulltext_available"] is False
    assert state["fulltext_required_papers"][0]["paper_id"] == "openalex:1"
    assert "未返回有效 PDF" in state["fulltext_required_papers"][0]["fulltext_error"]
    assert "未返回有效 PDF" in state["reading_warnings"][0]


def test_attach_remote_fulltexts_requires_user_decision_when_pdf_url_missing():
    state = attach_remote_fulltexts(
        {
            "selected_papers": [
                {
                    "paper_id": "openalex:no_pdf",
                    "title": "No PDF",
                    "source": "openalex",
                    "abstract": "Abstract fallback.",
                    "pdf_url": None,
                    "evidence_level": "abstract_only",
                }
            ],
            "evidence_levels": {"openalex:no_pdf": "abstract_only"},
        }
    )

    assert state["parsed_papers"] == {}
    assert state["fulltext_required_papers"][0]["paper_id"] == "openalex:no_pdf"
    assert "未找到可自动下载的开放全文 PDF" in state["reading_warnings"][0]


def test_attach_remote_fulltexts_tries_next_oa_pdf_candidate(tmp_path, monkeypatch):
    monkeypatch.setattr(remote_fulltext_tool, "REMOTE_PDF_DIR", tmp_path)
    requested_urls = []

    def fake_urlopen(request, timeout):
        requested_urls.append(request.full_url)
        if request.full_url.endswith("first"):
            return FakeResponse(b"<html>not a pdf</html>")
        return FakeResponse(_pdf_bytes("Fallback OA PDF content."))

    monkeypatch.setattr(remote_fulltext_tool, "urlopen", fake_urlopen)

    state = attach_remote_fulltexts(
        {
            "selected_papers": [
                {
                    "paper_id": "openalex:fallback",
                    "title": "OA Fallback Paper",
                    "source": "openalex",
                    "abstract": "Abstract fallback.",
                    "pdf_url": "https://example.org/first",
                    "pdf_urls": [
                        "https://example.org/first",
                        "https://repository.example.org/second.pdf",
                    ],
                    "evidence_level": "abstract_only",
                }
            ],
            "evidence_levels": {"openalex:fallback": "abstract_only"},
        }
    )

    assert requested_urls == [
        "https://example.org/first",
        "https://repository.example.org/second.pdf",
    ]
    assert state["evidence_levels"]["openalex:fallback"] == "full_text"
    assert state["selected_papers"][0]["pdf_url"].endswith("second.pdf")
    assert state["fulltext_required_papers"] == []


def test_reading_node_pauses_when_remote_fulltext_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(remote_fulltext_tool, "REMOTE_PDF_DIR", tmp_path)
    monkeypatch.setattr(
        remote_fulltext_tool,
        "urlopen",
        lambda request, timeout: FakeResponse(b"<html>not a pdf</html>"),
    )

    state = reading_node(
        {
            "selected_papers": [
                {
                    "paper_id": "arxiv:bad",
                    "title": "Bad PDF",
                    "source": "arxiv",
                    "abstract": "Abstract fallback.",
                    "pdf_url": "https://arxiv.org/pdf/bad",
                    "evidence_level": "abstract_only",
                }
            ],
            "evidence_levels": {"arxiv:bad": "abstract_only"},
        }
    )

    assert state["requires_user_action"] is True
    assert state["review_type"] == "fulltext_required"
    assert state["next_node"] == "human_review"
    assert state["review_items"][0]["paper_id"] == "arxiv:bad"
