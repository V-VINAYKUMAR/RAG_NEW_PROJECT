"""
Vector retrieval from ChromaDB.
"""

from dataclasses import dataclass

import chromadb
from sentence_transformers import SentenceTransformer

from config import (
    EMBEDDING_MODEL, CHROMA_PATH, COLLECTION_NAME,
    TOP_K, UNANSWERABLE_DISTANCE,
)

# Module-level singletons — loaded once per process
_embedder: SentenceTransformer | None = None
_collection = None


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


def _get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        _collection = client.get_collection(COLLECTION_NAME)
    return _collection


@dataclass
class RetrievedChunk:
    source: str          # document filename
    chunk_index: int
    text: str
    distance: float      # cosine distance (0 = identical, 1 = orthogonal)

    @property
    def similarity(self) -> float:
        return 1.0 - self.distance


def retrieve(question: str, k: int = TOP_K) -> list[RetrievedChunk]:
    """Return top-k most relevant chunks for the question."""
    embedder = _get_embedder()
    collection = _get_collection()

    query_embedding = embedder.encode([question], show_progress_bar=False).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for text, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append(RetrievedChunk(
            source=meta["source"],
            chunk_index=meta["chunk_index"],
            text=text,
            distance=dist,
        ))

    return chunks


def is_answerable(chunks: list[RetrievedChunk], threshold: float = UNANSWERABLE_DISTANCE) -> bool:
    """Return True if at least one chunk is close enough to be useful."""
    return bool(chunks) and chunks[0].distance < threshold
