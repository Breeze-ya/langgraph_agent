import pytest

from app.memory.embedding_factory import CachedEmbeddingFunction, build_embedding_runtime


def test_embedding_runtime_always_uses_dashscope(monkeypatch):
    monkeypatch.setenv("APP_DISABLE_DOTENV", "1")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.delenv("CHROMA_EMBEDDING_MODEL", raising=False)

    runtime = build_embedding_runtime()

    assert runtime.provider == "dashscope"
    assert runtime.model == "text-embedding-v4"
    assert runtime.collection_name.startswith("long_term_memory_dashscope_")


def test_dashscope_embedding_requires_api_key(monkeypatch):
    monkeypatch.setenv("APP_DISABLE_DOTENV", "1")
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)

    with pytest.raises(ValueError, match="DASHSCOPE_API_KEY"):
        build_embedding_runtime()


def test_cached_wrapper_keeps_underlying_chroma_identity():
    class FakeEmbedding:
        def name(self):
            return "openai"

        def get_config(self):
            return {"model_name": "text-embedding-v4"}

    wrapper = CachedEmbeddingFunction(FakeEmbedding(), "text-embedding-v4")

    assert wrapper.name() == "openai"
    assert wrapper.get_config() == {"model_name": "text-embedding-v4"}


def test_cached_wrapper_splits_dashscope_requests_into_ten_items(monkeypatch):
    calls = []

    class FakeEmbedding:
        def __call__(self, texts):
            assert len(texts) <= 10
            calls.append(list(texts))
            return [[float(index)] for index, _ in enumerate(texts)]

    monkeypatch.setattr("app.memory.embedding_factory.get_cache", lambda key: None)
    monkeypatch.setattr(
        "app.memory.embedding_factory.set_cache",
        lambda key, cache_type, value: None,
    )
    wrapper = CachedEmbeddingFunction(FakeEmbedding(), "text-embedding-v4")

    vectors = wrapper([f"document-{index}" for index in range(23)])

    assert [len(batch) for batch in calls] == [10, 10, 3]
    assert len(vectors) == 23
