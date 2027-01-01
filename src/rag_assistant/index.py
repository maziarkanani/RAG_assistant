"""The index: one SQLite file with the passages, their vectors and a full-text table."""

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunking import Chunk, heading

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS papers (
    id INTEGER PRIMARY KEY, path TEXT UNIQUE, digest TEXT, title TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY, paper_id INTEGER, section TEXT,
    first_page INTEGER, last_page INTEGER, text TEXT, vector BLOB
);
CREATE INDEX IF NOT EXISTS chunks_by_paper ON chunks (paper_id);
CREATE VIRTUAL TABLE IF NOT EXISTS words USING fts5 (
    heading, text, tokenize = 'porter unicode61'
);
"""

# Question words and glue that only add noise to a keyword search.
STOPWORDS = frozenset(
    "a an and are as at be been by can could did do does for from had has have how if in into is "
    "it its many much of on or so such than that the their them then there these they this those "
    "to used was we were what when where which while who whom whose why will with would".split()
)


@dataclass(frozen=True)
class Passage:
    id: int
    paper: str
    path: str
    section: str
    first_page: int
    last_page: int
    text: str
    score: float = 0.0

    @property
    def heading(self) -> str:
        return heading(self.paper, self.section)

    @property
    def source(self) -> str:
        if not self.first_page:
            return self.heading
        if self.first_page == self.last_page:
            return f"{self.heading}, p. {self.first_page}"
        return f"{self.heading}, pp. {self.first_page}-{self.last_page}"


@dataclass(frozen=True)
class Paper:
    id: int
    title: str
    path: str
    digest: str
    passages: int


class Index:
    def __init__(self, path: str | Path, embedding_model: str):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.executescript(SCHEMA)
        row = self.db.execute("SELECT value FROM settings WHERE key = 'embedding'").fetchone()
        if row is None:
            self.db.execute("INSERT INTO settings VALUES ('embedding', ?)", (embedding_model,))
            self.db.commit()
        elif row[0] != embedding_model:
            raise ValueError(
                f"{path} was built with {row[0]}, not {embedding_model}. "
                "Use that model, or index the papers again into a new file."
            )
        self._load_vectors()

    def _load_vectors(self):
        rows = self.db.execute("SELECT id, paper_id, vector FROM chunks ORDER BY id").fetchall()
        self._ids = np.array([r[0] for r in rows], dtype=np.int64)
        self._paper_ids = np.array([r[1] for r in rows], dtype=np.int64)
        self._vectors = (
            np.frombuffer(b"".join(r[2] for r in rows), dtype=np.float32).reshape(len(rows), -1)
            if rows
            else np.zeros((0, 1), dtype=np.float32)
        )

    def add(self, path: str, digest: str, title: str, chunks: list[Chunk], vectors: np.ndarray):
        """Store a paper, replacing an earlier version of the same file."""
        self.add_many([(path, digest, title, chunks, vectors)])

    def add_many(self, papers):
        with self.db:
            for path, digest, title, chunks, vectors in papers:
                self._delete(path)
                paper_id = self.db.execute(
                    "INSERT INTO papers (path, digest, title) VALUES (?, ?, ?)",
                    (path, digest, title),
                ).lastrowid
                for chunk, vector in zip(chunks, vectors, strict=True):
                    chunk_id = self.db.execute(
                        "INSERT INTO chunks (paper_id, section, first_page, last_page, text, "
                        "vector) VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            paper_id,
                            chunk.section,
                            chunk.first_page,
                            chunk.last_page,
                            chunk.text,
                            np.asarray(vector, dtype=np.float32).tobytes(),
                        ),
                    ).lastrowid
                    self.db.execute(
                        "INSERT INTO words (rowid, heading, text) VALUES (?, ?, ?)",
                        (chunk_id, heading(title, chunk.section), chunk.text),
                    )
        self._load_vectors()

    def remove(self, path: str):
        with self.db:
            self._delete(path)
        self._load_vectors()

    def _delete(self, path: str):
        row = self.db.execute("SELECT id FROM papers WHERE path = ?", (path,)).fetchone()
        if row is None:
            return
        self.db.execute(
            "DELETE FROM words WHERE rowid IN (SELECT id FROM chunks WHERE paper_id = ?)", row
        )
        self.db.execute("DELETE FROM chunks WHERE paper_id = ?", row)
        self.db.execute("DELETE FROM papers WHERE id = ?", row)

    def papers(self) -> list[Paper]:
        rows = self.db.execute(
            "SELECT p.id, p.title, p.path, p.digest, COUNT(c.id) FROM papers p "
            "LEFT JOIN chunks c ON c.paper_id = p.id GROUP BY p.id ORDER BY p.title"
        )
        return [Paper(*row) for row in rows]

    def find_papers(self, name: str) -> list[int]:
        """Papers whose title or file name contains the given text."""
        name = name.lower()
        return [
            p.id
            for p in self.papers()
            if name in p.title.lower() or name in Path(p.path).name.lower()
        ]

    def search_vectors(
        self, vector: np.ndarray, limit: int, papers: list[int] | None = None
    ) -> list[tuple[int, float]]:
        """Exact cosine search. Fast enough well past a hundred thousand passages."""
        ids, vectors = self._ids, self._vectors
        if papers is not None:
            keep = np.isin(self._paper_ids, papers)
            ids, vectors = ids[keep], vectors[keep]
        if not len(ids):
            return []
        scores = vectors @ vector
        top = np.argsort(-scores, kind="stable")[:limit]
        return [(int(ids[i]), float(scores[i])) for i in top]

    def search_words(
        self, query: str, limit: int, papers: list[int] | None = None
    ) -> list[tuple[int, float]]:
        """BM25 over the headings and the text."""
        words = dict.fromkeys(re.findall(r"\w+", query.lower()))
        terms = [w for w in words if w not in STOPWORDS] or list(words)
        if not terms:
            return []
        sql = "SELECT words.rowid, -bm25(words) FROM words "
        values: list = []
        where = "WHERE words MATCH ? "
        values.append(" OR ".join(f'"{t}"' for t in terms))
        if papers is not None:
            sql += "JOIN chunks ON chunks.id = words.rowid "
            where += f"AND chunks.paper_id IN ({','.join('?' * len(papers))}) "
            values += papers
        rows = self.db.execute(f"{sql}{where}ORDER BY bm25(words) LIMIT ?", (*values, limit))
        return [(row[0], row[1]) for row in rows]

    def passages(self, scored: list[tuple[int, float]]) -> list[Passage]:
        found = []
        for chunk_id, score in scored:
            row = self.db.execute(
                "SELECT c.id, p.title, p.path, c.section, c.first_page, c.last_page, c.text "
                "FROM chunks c JOIN papers p ON p.id = c.paper_id WHERE c.id = ?",
                (chunk_id,),
            ).fetchone()
            found.append(Passage(*row, score))
        return found

    def __len__(self) -> int:
        return len(self._ids)
