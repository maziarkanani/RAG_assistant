"""The compared systems, built from the package's own index and retriever."""

import hashlib
import os
from pathlib import Path

import numpy as np

from rag_assistant.chunking import Chunk, chunk_document, heading
from rag_assistant.documents import Document
from rag_assistant.index import Index

CACHE = Path(os.environ.get("RAG_EVAL_CACHE", Path(__file__).parent / "cache"))


def original_chunks(document: Document) -> list[Chunk]:
    """What the first version of this project did: 1,000 characters, 150 overlap."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    parts, section = [document.title], ""
    for paragraph in document.paragraphs:
        if paragraph.section != section:
            section = paragraph.section
            parts.append(section)
        parts.append(paragraph.text)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    return [Chunk(text, "", 1, 1) for text in splitter.split_text("\n\n".join(parts))]


def build_index(documents: dict, embedder, style: str = "sections", max_words: int = 180) -> Index:
    """style: original, sections, or sections-plain (no title and section in front)."""
    papers = []
    for name, document in documents.items():
        if style == "original":
            chunks = original_chunks(document)
        else:
            chunks = chunk_document(document, max_words)
        papers.append((name, document.title if style == "sections" else "", chunks))
    texts = [
        f"{heading(title, c.section)}\n{c.text}" if title else c.text
        for _, title, chunks in papers
        for c in chunks
    ]
    vectors = embed_cached(texts, embedder)

    index, rows, start = Index(":memory:", embedder.name), [], 0
    for name, title, chunks in papers:
        if not title:
            chunks = [Chunk(c.text, "", 1, 1) for c in chunks]
        rows.append((name, "", title, chunks, vectors[start : start + len(chunks)]))
        start += len(chunks)
    index.add_many(rows)
    return index


def embed_cached(texts: list[str], embedder) -> np.ndarray:
    key = hashlib.sha256("\0".join([embedder.name, *texts]).encode()).hexdigest()[:16]
    path = CACHE / f"vectors-{key}.npy"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(path, embedder.embed_passages(texts))
    return np.load(path)
