"""
Document loading, chunking, embedding, and storage.

Usage:
    from ingest import ingest_documents
    ingest_documents("./data")
"""

import re
import json
from pathlib import Path
from typing import Iterator

import chromadb
from sentence_transformers import SentenceTransformer

from config import (
    CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL,
    CHROMA_PATH, COLLECTION_NAME,
)


def _iter_documents(data_dir: str) -> Iterator[tuple[str, str]]:
    """Yield (doc_id, text) for each readable document under data_dir."""
    root = Path(data_dir)
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(root))
        suffix = path.suffix.lower()

        if suffix in (".txt", ".md", ".rst"):
            try:
                yield rel, path.read_text(encoding="utf-8", errors="replace")
            except Exception as e:
                print(f"  ⚠  {rel}: {e}")

        elif suffix == ".pdf":
            try:
                import fitz  # PyMuPDF
                doc = fitz.open(str(path))
                text = "\n\n".join(page.get_text() for page in doc)
                doc.close()
                if text.strip():
                    yield rel, text
            except ImportError:
                print("  PyMuPDF not installed — skipping PDFs. pip install PyMuPDF")
            except Exception as e:
                print(f"  ⚠  {rel}: {e}")

        elif suffix == ".json":
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, str):
                    yield rel, data
                elif isinstance(data, dict):
                    for key in ("text", "content", "body"):
                        if key in data and isinstance(data[key], str):
                            yield rel, data[key]
                            break
                elif isinstance(data, list):
                    for i, item in enumerate(data):
                        if isinstance(item, dict):
                            for key in ("text", "content", "body"):
                                if key in item and isinstance(item[key], str):
                                    yield f"{rel}[{i}]", item[key]
                                    break
            except Exception as e:
                print(f"  ⚠  {rel}: {e}")


def _clean(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)   # collapse excess blank lines
    text = re.sub(r"[ \t]+", " ", text)       # collapse inline spaces
    return text.strip()


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """
    Split text into overlapping chunks.

    Priority for split points: paragraph boundary > sentence end > word boundary.
    Avoids splitting mid-word and keeps chunks within chunk_size characters.
    """
    text = _clean(text)
    if len(text) <= chunk_size:
        return [text] if text else []

    chunks: list[str] = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end == len(text):
            chunk = text[start:].strip()
            if chunk:
                chunks.append(chunk)
            break

        # Try to break at a natural boundary (largest gap first)
        for sep in ("\n\n", ". ", "! ", "? ", "\n", " "):
            pos = text.rfind(sep, start + overlap, end)
            if pos != -1:
                end = pos + len(sep)
                break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        start = end - overlap

    return chunks


def ingest_documents(
    data_dir: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> None:
    """Full ingest pipeline: load → chunk → embed → store."""
    print(f"\n[1/4] Scanning documents in: {data_dir}")

    client = chromadb.PersistentClient(path=CHROMA_PATH)

    # Wipe old index so re-ingests are idempotent
    try:
        client.delete_collection(COLLECTION_NAME)
        print("      Cleared previous index.")
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    print(f"[2/4] Loading embedding model: {EMBEDDING_MODEL}")
    embedder = SentenceTransformer(EMBEDDING_MODEL)

    BATCH = 128
    ids, texts, metas = [], [], []
    doc_count = chunk_count = 0

    print("[3/4] Chunking and embedding …")

    def _flush():
        if not ids:
            return
        embs = embedder.encode(texts, show_progress_bar=False, batch_size=64).tolist()
        collection.add(ids=ids, documents=texts, embeddings=embs, metadatas=metas)
        ids.clear(); texts.clear(); metas.clear()

    for doc_id, raw_text in _iter_documents(data_dir):
        chunks = chunk_text(raw_text, chunk_size, overlap)
        if not chunks:
            continue
        doc_count += 1
        print(f"      {doc_id}  ({len(chunks)} chunks)")

        for i, chunk in enumerate(chunks):
            ids.append(f"{doc_id}::chunk_{i}")
            texts.append(chunk)
            metas.append({"source": doc_id, "chunk_index": i})
            chunk_count += 1
            if len(ids) >= BATCH:
                _flush()

    _flush()

    if doc_count == 0:
        print("\n  No documents found! Make sure --data-dir contains .txt / .pdf / .md / .json files.")
        return

    print(f"\n[4/4] Done. Indexed {doc_count} docs → {chunk_count} chunks  (saved to {CHROMA_PATH})")
