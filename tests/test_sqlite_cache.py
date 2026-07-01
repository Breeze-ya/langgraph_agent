from pathlib import Path

import fitz

from app.cache.cache_keys import (
    embedding_cache_key,
    rerank_cache_key,
    search_cache_key,
    stable_hash,
    structured_summary_cache_key,
    unpaywall_cache_key,
)
from app.cache.sqlite_cache import SQLiteCache
from app.memory.embedding_factory import CachedEmbeddingFunction
from app.memory import summarizer
from app.tools import paper_rank_tool
from app.tools.pdf_parse_tool import parse_pdf_text
from app.tools.schemas import Paper


def test_sqlite_cache_round_trip_and_exists(tmp_path: Path):
    cache = SQLiteCache(tmp_path / "cache.db")
    value = {"results": [{"paper_id": "paper-1"}]}

    cache.set("search:test", "search_arxiv", value)

    assert cache.exists("search:test") is True
    assert cache.get("search:test") == value
    assert cache.get("missing") is None


def test_cache_keys_are_stable_for_equivalent_inputs():
    assert stable_hash({"b": 2, "a": 1}) == stable_hash({"a": 1, "b": 2})
    assert search_cache_key("arxiv", "RAG evaluation", 10) == search_cache_key(
        "arxiv", "RAG   evaluation", 10
    )
    assert unpaywall_cache_key(" 10.1000/ABC ") == "unpaywall:10.1000/abc"
    assert embedding_cache_key("same text", "model") == embedding_cache_key(
        "same text", "model"
    )
    candidates = [{"paper_id": "p1"}, {"paper_id": "p2"}]
    assert rerank_cache_key("query", candidates, "ranker") == rerank_cache_key(
        "query", candidates, "ranker"
    )
    assert structured_summary_cache_key("p1", "model") == "summary:model:p1"


def test_pdf_parse_uses_cache_on_second_call(tmp_path: Path, monkeypatch):
    pdf_path = tmp_path / "sample.pdf"
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Cached PDF text")
    document.save(pdf_path)
    document.close()
    memory_cache = {}
    monkeypatch.setattr("app.tools.pdf_parse_tool.get_cache", memory_cache.get)
    monkeypatch.setattr(
        "app.tools.pdf_parse_tool.set_cache",
        lambda key, cache_type, value: memory_cache.__setitem__(key, value),
    )

    first = parse_pdf_text(str(pdf_path), paper_id="paper-cache")
    second = parse_pdf_text(str(pdf_path), paper_id="paper-cache")

    assert first.metadata["sqlite_cache_hit"] is False
    assert second.metadata["sqlite_cache_hit"] is True
    assert second.result["text"] == first.result["text"]


def test_embedding_wrapper_reuses_cached_vector(monkeypatch):
    memory_cache = {}
    calls = []

    class FakeEmbedding:
        def __call__(self, texts):
            calls.append(list(texts))
            return [[float(len(text))] for text in texts]

    monkeypatch.setattr("app.memory.embedding_factory.get_cache", memory_cache.get)
    monkeypatch.setattr(
        "app.memory.embedding_factory.set_cache",
        lambda key, cache_type, value: memory_cache.__setitem__(key, value),
    )
    cached = CachedEmbeddingFunction(FakeEmbedding(), "fake-model")

    assert cached(["abc"]) == [[3.0]]
    assert cached(["abc"]) == [[3.0]]
    assert calls == [["abc"]]


def test_rerank_and_structured_summary_use_cache(monkeypatch):
    rank_cache = {}
    monkeypatch.setattr(paper_rank_tool, "get_cache", rank_cache.get)
    monkeypatch.setattr(
        paper_rank_tool,
        "set_cache",
        lambda key, cache_type, value: rank_cache.__setitem__(key, value),
    )
    papers = [
        Paper(
            paper_id="paper-rank",
            title="RAG Evaluation",
            authors=[],
            source="test",
            abstract="RAG evaluation benchmark",
        )
    ]
    first_rank = paper_rank_tool.rank_papers(papers, "RAG evaluation")
    second_rank = paper_rank_tool.rank_papers(papers, "RAG evaluation")

    summary_cache = {}
    monkeypatch.setattr(summarizer, "get_cache", summary_cache.get)
    monkeypatch.setattr(
        summarizer,
        "set_cache",
        lambda key, cache_type, value: summary_cache.__setitem__(key, value),
    )
    paper = {
        "paper_id": "paper-summary-cache",
        "title": "Summary Paper",
        "full_text": "Introduction background. Method benchmark. Conclusion limitation.",
    }
    first_summary = summarizer.summarize_paper_text(paper, "benchmark")
    second_summary = summarizer.summarize_paper_text(paper, "benchmark")

    assert second_rank[0].model_dump() == first_rank[0].model_dump()
    assert rank_cache
    assert first_summary["cache_hit"] is False
    assert second_summary["cache_hit"] is True
