import re
import zlib

import numpy as np
import pytest

from rag_assistant import Assistant, Settings


class WordEmbedder:
    """Bag of hashed words: enough to make related texts similar, without a model."""

    name = "words"

    def embed_passages(self, texts):
        vectors = np.zeros((len(texts), 256), dtype=np.float32)
        for row, text in zip(vectors, texts, strict=True):
            for word in re.findall(r"\w+", text.lower()):
                row[zlib.crc32(word.encode()) % 256] += 1
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)

    def embed_query(self, text):
        return self.embed_passages([text])[0]


class OverlapReranker:
    def score(self, query, passages):
        words = set(re.findall(r"\w+", query.lower()))
        return [len(words & set(re.findall(r"\w+", p.lower()))) / len(words) for p in passages]


@pytest.fixture
def make_assistant(tmp_path):
    def make(llm=None, **settings):
        return Assistant(
            Settings(
                index_path=str(tmp_path / "index.sqlite"), embedding_model="words", **settings
            ),
            embedder=WordEmbedder(),
            reranker=OverlapReranker(),
            llm=llm,
        )

    return make


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "papers"
    folder.mkdir()
    (folder / "bees.md").write_text(
        "# Waggle dances\n\n## Method\n\nWe filmed 42 hives in Galway for two summers.\n\n"
        "## Results\n\nBees danced longer when the flowers were far away.\n"
    )
    (folder / "rocks.md").write_text(
        "# Basalt columns\n\n## Method\n\nWe measured 300 columns with a laser scanner.\n\n"
        "## References\n\nSmith 2001. Cooling of hives of basalt.\n"
    )
    return folder
