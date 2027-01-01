"""Cutting a document into passages along its own structure."""

import re
from dataclasses import dataclass

from .documents import Document

SKIPPED_SECTIONS = re.compile(r"^(?:[\dIVX.]+\s+)?(?:references|bibliography)\b", re.IGNORECASE)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


@dataclass
class Chunk:
    text: str
    section: str
    first_page: int
    last_page: int


def heading(title: str, section: str) -> str:
    """The line put in front of a passage when it is indexed and reranked."""
    return f"{title} | {section}" if section else title


def chunk_document(document: Document, max_words: int = 180) -> list[Chunk]:
    """Pack paragraphs of one section together, up to max_words.

    A passage never crosses a section boundary. Paragraphs are only cut, at sentence
    ends, when they are longer than max_words on their own.
    """
    chunks: list[Chunk] = []
    parts: list[str] = []
    words = 0
    section, first_page, last_page = "", 0, 0

    def flush():
        nonlocal words
        if parts:
            chunks.append(Chunk("\n".join(parts), section, first_page, last_page))
            parts.clear()
            words = 0

    for paragraph in document.paragraphs:
        if SKIPPED_SECTIONS.match(paragraph.section):
            continue
        if paragraph.section != section:
            flush()
            section = paragraph.section
        for piece in split_long(paragraph.text, max_words):
            length = len(piece.split())
            if words + length > max_words:
                flush()
            if not parts:
                first_page = paragraph.page
            last_page = paragraph.page
            parts.append(piece)
            words += length
    flush()
    return chunks


def split_long(text: str, max_words: int) -> list[str]:
    if len(text.split()) <= max_words:
        return [text]
    pieces: list[str] = []
    current: list[str] = []
    words = 0
    for sentence in SENTENCE_END.split(text):
        tokens = sentence.split()
        # Tables and formulas can run for hundreds of words without a full stop.
        for start in range(0, len(tokens), max_words):
            part = tokens[start : start + max_words]
            if current and words + len(part) > max_words:
                pieces.append(" ".join(current))
                current, words = [], 0
            current.append(" ".join(part))
            words += len(part)
    if current:
        pieces.append(" ".join(current))
    return pieces
