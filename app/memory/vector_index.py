from pathlib import Path
from typing import Any

from app.memory.embedding_factory import build_embedding_runtime
from app.memory.schemas import MemoryIndexRecord, MemoryReference


DEFAULT_CHROMA_PATH = Path("data/memory/chroma")
DEFAULT_COLLECTION_NAME = "long_term_memory"


class ChromaMemoryIndex:
    def __init__(
        self,
        persist_path: str | Path = DEFAULT_CHROMA_PATH,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedding_function: Any | None = None,
    ) -> None:
        import chromadb

        self.persist_path = Path(persist_path)
        self.persist_path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_path))
        if embedding_function is None:
            runtime = build_embedding_runtime()
            self.embedding_function = runtime.function
            collection_name = runtime.collection_name
        else:
            self.embedding_function = embedding_function
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"description": "Approved long-term memory semantic index"},
        )

    def upsert(self, records: list[MemoryIndexRecord]) -> int:
        if not records:
            return 0
        self.collection.upsert(
            ids=[record.vector_id for record in records],
            documents=[record.document for record in records],
            metadatas=[record.metadata for record in records],
        )
        return len(records)

    def query(
        self,
        topic: str,
        top_k: int = 8,
        max_distance: float = 0.75,
    ) -> list[MemoryReference]:
        collection_count = self.collection.count()
        if collection_count <= 0:
            return []

        result = self.collection.query(
            query_texts=[topic],
            n_results=min(max(1, top_k), collection_count),
            include=["metadatas", "distances"],
        )
        ids_batches = result.get("ids")
        metadata_batches = result.get("metadatas")
        distance_batches = result.get("distances")
        if ids_batches is None or len(ids_batches) == 0:
            return []

        ids = ids_batches[0]
        metadatas = metadata_batches[0] if metadata_batches is not None else []
        distances = distance_batches[0] if distance_batches is not None else []
        references: list[MemoryReference] = []
        for index, vector_id in enumerate(ids):
            metadata = metadatas[index] if index < len(metadatas) else {}
            distance = float(distances[index]) if index < len(distances) else None
            if distance is not None and distance > max_distance:
                continue
            try:
                references.append(
                    MemoryReference(
                        vector_id=str(vector_id),
                        memory_type=str(metadata.get("memory_type", "")),
                        topic=str(metadata.get("topic", "")),
                        record_key=str(metadata.get("record_key", "")),
                        distance=distance,
                    )
                )
            except (TypeError, ValueError):
                continue
        return references

    def count(self) -> int:
        return self.collection.count()
