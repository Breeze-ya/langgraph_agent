import hashlib
import os
from dataclasses import dataclass

from app.config.env import load_env_file
from app.cache.cache_keys import embedding_cache_key
from app.cache.sqlite_cache import get_cache, set_cache


DASHSCOPE_MAX_BATCH_SIZE = 10


@dataclass(frozen=True)
class EmbeddingRuntime:
    provider: str
    model: str
    collection_name: str
    function: object


class CachedEmbeddingFunction:
    def __init__(
        self,
        function: object,
        model_name: str,
        batch_size: int = DASHSCOPE_MAX_BATCH_SIZE,
    ) -> None:
        self._function = function
        self._model_name = model_name
        self._batch_size = max(1, min(batch_size, DASHSCOPE_MAX_BATCH_SIZE))

    def __call__(self, input):
        texts = list(input)
        vectors: list[list[float] | None] = [None] * len(texts)
        missing_texts = []
        missing_indices = []
        for index, text in enumerate(texts):
            cached = get_cache(embedding_cache_key(str(text), self._model_name))
            if isinstance(cached, list):
                vectors[index] = cached
            else:
                missing_texts.append(text)
                missing_indices.append(index)
        if missing_texts:
            for start in range(0, len(missing_texts), self._batch_size):
                batch_texts = missing_texts[start : start + self._batch_size]
                batch_indices = missing_indices[start : start + self._batch_size]
                computed = self._function(batch_texts)
                for index, vector in zip(batch_indices, computed):
                    normalized = _vector_list(vector)
                    vectors[index] = normalized
                    set_cache(
                        embedding_cache_key(str(texts[index]), self._model_name),
                        "embedding",
                        normalized,
                    )
        return vectors

    @staticmethod
    def name() -> str:
        """向 Chroma 暴露被包装函数的稳定身份。

        SQLite 缓存只改变 embedding 的调用方式，不改变向量模型本身。
        如果在这里使用包装器自己的名字，已有 collection 会被 Chroma
        误判为更换了 embedding function，进而拒绝打开持久化索引。
        """
        # 当前项目只允许 DashScope，其 Chroma 适配器使用 openai 兼容协议。
        return "openai"

    def get_config(self) -> dict:
        return self._function.get_config()

    def __getattr__(self, name: str):
        return getattr(self._function, name)


def build_embedding_runtime() -> EmbeddingRuntime:
    load_env_file()
    return _dashscope_runtime(
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        api_base=os.getenv(
            "DASHSCOPE_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        ),
        model=os.getenv("CHROMA_EMBEDDING_MODEL", "text-embedding-v4"),
    )


def _dashscope_runtime(
    api_key: str | None,
    api_base: str | None,
    model: str,
) -> EmbeddingRuntime:
    if not api_key:
        raise ValueError("DashScope Embedding 缺少 DASHSCOPE_API_KEY")
    from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

    return EmbeddingRuntime(
        provider="dashscope",
        model=model,
        collection_name=_collection_name("dashscope", model),
        function=CachedEmbeddingFunction(
            OpenAIEmbeddingFunction(
                api_base=api_base,
                model_name=model,
                api_key_env_var="DASHSCOPE_API_KEY",
            ),
            model,
        ),
    )


def _collection_name(provider: str, model: str) -> str:
    digest = hashlib.sha256(f"{provider}:{model}".encode("utf-8")).hexdigest()[:10]
    return f"long_term_memory_{provider}_{digest}"


def _vector_list(vector) -> list[float]:
    if hasattr(vector, "tolist"):
        vector = vector.tolist()
    return [float(value) for value in vector]
