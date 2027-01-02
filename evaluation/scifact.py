"""Finding the right paper for a claim: SciFact, as used in BEIR.

    python -m evaluation.scifact --out evaluation/results/scifact.json

300 claims, 5,183 abstracts, scored by nDCG@10 and recall@10 over the cited papers.
"""

import argparse
import json
from pathlib import Path

from rag_assistant.chunking import Chunk
from rag_assistant.config import Settings
from rag_assistant.index import Index
from rag_assistant.models import make_embedder, make_reranker
from rag_assistant.retrieval import Retriever, fuse

from . import data
from .metrics import interval, ndcg
from .systems import embed_cached


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerank-top", type=int, default=Settings.rerank_top)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    settings = Settings.from_env()
    embedder = make_embedder(settings.embedding_model, settings.dtype)
    reranker = make_reranker(settings.reranker_model, settings.dtype)
    documents, claims = data.scifact()
    vectors = embed_cached([f"{title}\n{text}" for title, text in documents.values()], embedder)
    index = Index(":memory:", embedder.name)
    index.add_many(
        (str(name), "", title, [Chunk(text, "", 1, 1)], [vector])
        for (name, (title, text)), vector in zip(documents.items(), vectors, strict=True)
    )
    retriever = Retriever(index, embedder, reranker, settings.candidates, args.rerank_top)

    scores: dict[str, list[tuple[float, float]]] = {}
    for count, (claim, relevant) in enumerate(claims, 1):
        if count % 25 == 0:
            print(f"{count}/{len(claims)}", flush=True)
        vector = embedder.embed_query(claim)
        dense = [i for i, _ in index.search_vectors(vector, settings.candidates)]
        words = [i for i, _ in index.search_words(claim, settings.candidates)]
        hybrid = index.passages(fuse([dense, words]))
        found = {
            "vectors": index.passages([(i, 0) for i in dense[:10]]),
            "words": index.passages([(i, 0) for i in words[:10]]),
            "hybrid": hybrid,
            "reranked": retriever.rerank(claim, hybrid[: args.rerank_top]),
        }
        for name, passages in found.items():
            ranking = [int(p.path) for p in passages[:10]]
            recall = len(relevant & set(ranking)) / len(relevant)
            scores.setdefault(name, []).append((ndcg(ranking, relevant), recall))

    report = {}
    for name, pairs in scores.items():
        report[name] = {}
        for metric, values in zip(("ndcg@10", "recall@10"), zip(*pairs, strict=True), strict=True):
            low, high = interval(values, range(len(values)))
            report[name][metric] = {"mean": sum(values) / len(values), "low": low, "high": high}
        print(name, {m: round(v["mean"], 3) for m, v in report[name].items()})
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
