"""How much of the evidence marked by QASPER's annotators reaches the language model?

    python -m evaluation.retrieval --split test --out evaluation/results/retrieval.json

Questions are asked about one known paper, so each search is limited to that paper.
"""

import argparse
import json
from pathlib import Path

from rag_assistant.config import Settings
from rag_assistant.models import make_embedder, make_reranker
from rag_assistant.retrieval import Retriever, fuse

from . import data
from .metrics import evidence_recall, interval
from .systems import build_index

BUDGETS = (3000, 6000)


def rankings(index, embedder, reranker, questions, candidates=50, top=20):
    """Yield, per question, the passage texts as ranked by each kind of search."""
    paper_ids = {p.path: p.id for p in index.papers()}
    retriever = Retriever(index, embedder, reranker, candidates, top)
    for question in questions:
        scope = [paper_ids[question.paper]]
        vector = embedder.embed_query(question.text)
        dense = index.search_vectors(vector, candidates, scope)
        words = index.search_words(question.text, candidates, scope)
        hybrid = index.passages(fuse([[i for i, _ in dense], [i for i, _ in words]]))
        found = {
            "vectors": index.passages(dense),
            "words": index.passages(words),
            "hybrid": hybrid,
        }
        if reranker:
            found["reranked"] = retriever.rerank(question.text, hybrid[:top]) + hybrid[top:]
        yield question, found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--papers", type=int, help="evaluate on a random sample of papers")
    parser.add_argument("--styles", nargs="+", default=["original", "sections-plain", "sections"])
    parser.add_argument("--chunk-words", type=int, default=Settings.chunk_words)
    parser.add_argument("--rerank-top", type=int, default=Settings.rerank_top)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    settings = Settings.from_env()
    embedder = make_embedder(settings.embedding_model, settings.dtype)
    reranker = None
    if not args.no_rerank:
        reranker = make_reranker(settings.reranker_model, settings.dtype)
    documents, questions = data.qasper(args.split, args.papers)
    questions = [q for q in questions if any(q.evidence)]
    groups = [q.paper for q in questions]

    scores: dict[str, dict[int, list[float]]] = {}
    for style in args.styles:
        index = build_index(documents, embedder, style, args.chunk_words)
        rerank = reranker if style == "sections" else None
        for question, found in rankings(index, embedder, rerank, questions, top=args.rerank_top):
            for name, passages in found.items():
                texts = [p.text for p in passages]
                row = scores.setdefault(f"{style}/{name}", {b: [] for b in BUDGETS})
                for budget in BUDGETS:
                    row[budget].append(evidence_recall(question.evidence, texts, budget))

    report = {"split": args.split, "papers": len(documents), "questions": len(questions)}
    report["systems"] = {}
    for name, row in scores.items():
        line = {}
        for budget, values in row.items():
            low, high = interval(values, groups)
            mean = sum(values) / len(values)
            line[budget] = {"recall": mean, "low": low, "high": high}
        report["systems"][name] = line
        print(f"{name:26}" + "".join(
            f"  {b} chars: {v['recall']:.3f} [{v['low']:.3f}, {v['high']:.3f}]"
            for b, v in line.items()
        ))  # fmt: skip
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")
        per_question = {n: {b: [round(x, 4) for x in v] for b, v in r.items()}
                        for n, r in scores.items()}  # fmt: skip
        args.out.with_suffix(".questions.json").write_text(
            json.dumps({"id": [q.id for q in questions], "paper": groups, **per_question})
        )


if __name__ == "__main__":
    main()
