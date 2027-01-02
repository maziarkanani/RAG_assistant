"""How much of the evidence marked by QASPER's annotators reaches the language model?

    python -m evaluation.retrieval --split test --out evaluation/results/retrieval.json

Questions are asked about one known paper, so each search is limited to that paper.
"""

import argparse
import json
from pathlib import Path

from rag_assistant.config import Settings
from rag_assistant.models import make_embedder, make_reranker
from rag_assistant.retrieval import Retriever, fit, fuse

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
    # What each version really hands over: the first one its top three pieces, the current
    # one as many whole passages as fit.
    as_used: dict[str, list[tuple[float, int]]] = {}
    for style in args.styles:
        index = build_index(documents, embedder, style, args.chunk_words)
        rerank = reranker if style == "sections" else None
        for question, found in rankings(index, embedder, rerank, questions, top=args.rerank_top):
            if style == "original":
                given = [p.text for p in found["vectors"][:3]]
                as_used.setdefault("first version", []).append(hand_over(question, given))
            elif "reranked" in found:
                given = [p.text for p in fit(found["reranked"], settings.context_chars)]
                as_used.setdefault("current", []).append(hand_over(question, given))
            for name, passages in found.items():
                texts = [p.text for p in passages]
                row = scores.setdefault(f"{style}/{name}", {b: [] for b in BUDGETS})
                for budget in BUDGETS:
                    row[budget].append(evidence_recall(question.evidence, texts, budget))

    report = {"split": args.split, "papers": len(documents), "questions": len(questions)}
    report |= summarise(scores, groups)
    report["as_used"] = {
        name: {
            "recall": mean_and_interval([recall for recall, _ in pairs], groups),
            "characters": round(sum(size for _, size in pairs) / len(pairs)),
        }
        for name, pairs in as_used.items()
    }
    print("as used:", report["as_used"])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")
        rows = {
            name: {b: [round(x, 4) for x in values] for b, values in row.items()}
            for name, row in scores.items()
        }
        args.out.with_suffix(".questions.json").write_text(
            json.dumps({"id": [q.id for q in questions], "paper": groups, "recall": rows})
        )


def hand_over(question, texts: list[str]) -> tuple[float, int]:
    size = sum(map(len, texts))
    return evidence_recall(question.evidence, texts, size), size


def summarise(scores: dict, groups: list[str]) -> dict:
    """Mean recall of every system, and its gain over the first one, question by question."""
    systems: dict[str, dict] = {}
    first = next(iter(scores))
    for name, row in scores.items():
        systems[name] = {}
        for budget, values in row.items():
            gains = [x - y for x, y in zip(values, scores[first][budget], strict=True)]
            systems[name][budget] = {
                "recall": mean_and_interval(values, groups),
                "gain": mean_and_interval(gains, groups),
            }
        print(
            f"{name:24}"
            + "".join(
                f"  {budget} chars: {_show(v['recall'])}, gain {_show(v['gain'])}"
                for budget, v in systems[name].items()
            )
        )
    return {"compared_with": first, "systems": systems}


def mean_and_interval(values: list[float], groups: list[str]) -> list[float]:
    return [round(float(x), 4) for x in (sum(values) / len(values), *interval(values, groups))]


def _show(numbers: list[float]) -> str:
    return "{:.3f} [{:.3f}, {:.3f}]".format(*numbers)


if __name__ == "__main__":
    main()
