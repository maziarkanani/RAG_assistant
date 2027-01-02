"""Finding passages: two searches, rank fusion, then a reranker."""

from dataclasses import replace

from .index import Index, Passage
from .models import Embedder, Reranker


def fuse(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion (Cormack et al., 2009)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: -pair[1])


class Retriever:
    def __init__(
        self,
        index: Index,
        embedder: Embedder,
        reranker: Reranker | None = None,
        candidates: int = 50,
        rerank_top: int = 20,
    ):
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self.candidates = candidates
        self.rerank_top = rerank_top

    def search(self, query: str, papers: list[int] | None = None) -> list[Passage]:
        vector = self.embedder.embed_query(query)
        fused = fuse(
            [
                [i for i, _ in self.index.search_vectors(vector, self.candidates, papers)],
                [i for i, _ in self.index.search_words(query, self.candidates, papers)],
            ]
        )
        passages = self.index.passages(fused)
        if self.reranker is None:
            return passages
        return self.rerank(query, passages[: self.rerank_top]) + passages[self.rerank_top :]

    def rerank(self, query: str, passages: list[Passage]) -> list[Passage]:
        if not passages:
            return []
        scores = self.reranker.score(query, [f"{p.heading}\n{p.text}" for p in passages])
        scored = [replace(p, score=s) for p, s in zip(passages, scores, strict=True)]
        return sorted(scored, key=lambda p: -p.score)


def fit(passages: list[Passage], max_chars: int) -> list[Passage]:
    """The best passages that fit the context, always at least one."""
    chosen: list[Passage] = []
    used = 0
    for passage in passages:
        if chosen and used + len(passage.text) > max_chars:
            break
        chosen.append(passage)
        used += len(passage.text)
    return chosen
