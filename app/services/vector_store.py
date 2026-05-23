"""Vector store wrapper around ChromaDB with OpenAI embeddings."""
import os

# Disable Chroma's anonymous telemetry (avoids noisy log lines).
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from typing import List

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from app.core.config import get_settings


class VectorStore:
    """Thin singleton-style wrapper over a persistent Chroma collection."""

    _instance: "VectorStore | None" = None

    def __init__(self) -> None:
        settings = get_settings()
        self._embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.openai_api_key,
        )
        self._store = Chroma(
            collection_name=settings.collection_name,
            embedding_function=self._embeddings,
            persist_directory=settings.chroma_dir,
        )

    @classmethod
    def instance(cls) -> "VectorStore":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def add_chunks(self, chunks: List[Document]) -> int:
        """Embed and persist chunks. Returns number added."""
        if not chunks:
            return 0
        self._store.add_documents(chunks)
        return len(chunks)

    def similarity_search(self, query: str, k: int) -> List[Document]:
        return self._store.similarity_search(query, k=k)

    def get_retriever(self, k: int):
        return self._store.as_retriever(search_kwargs={"k": k})

    def count(self) -> int:
        """Total number of stored chunks."""
        return self._store._collection.count()

    def list_documents(self) -> List[str]:
        """Distinct source filenames currently in the store."""
        data = self._store._collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []
        sources = {m.get("source", "unknown") for m in metadatas}
        return sorted(sources)
