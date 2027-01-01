"""Answer quality on QASPER with a language model in the loop.

    python -m evaluation.answers --split test --papers 150 --questions 120 \\
        --out evaluation/results/answers.json

Uses whatever chat server RAG_LLM_BASE_URL points to. Compared are the first version of
this project (1,000-character pieces, vector search, top 3, LangChain's prompt), the
current one, and the current one with follow-up searches. "original-prompted" gives the
first version's passages to the current prompt, which separates retrieval from prompting.
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

from rag_assistant.answering import NOT_FOUND, write_answer
from rag_assistant.assistant import chat_model
from rag_assistant.config import Settings
from rag_assistant.models import make_embedder, make_reranker
from rag_assistant.retrieval import Retriever, fit

from . import data
from .metrics import answer_f1, covered, interval
from .systems import build_index

# The default prompt of LangChain's RetrievalQA chain, which the first version used.
LANGCHAIN_PROMPT = (
    "Use the following pieces of context to answer the user's question. \n"
    "If you don't know the answer, just say that you don't know, don't try to make up an "
    "answer.\n----------------\n{context}"
)
REFUSAL = re.compile(
    r"(don't|do not|doesn't|does not|cannot|can't) (know|mention|specify|provide|contain|state|"
    r"say|answer|determine|explicitly|include|find)|not (specified|mentioned|provided|stated|"
    r"explicitly|contain|available)|no (mention|information)",
    re.IGNORECASE,
)

SYSTEMS = ["original", "original-prompted", "current", "followups"]


def strip_citations(text: str) -> str:
    return " ".join(re.sub(r"\s*\[\d+\]", "", text).split())


class Original:
    def __init__(self, index, embedder, complete, new_prompt=False):
        self.index, self.embedder, self.complete = index, embedder, complete
        self.new_prompt = new_prompt

    def __call__(self, question, scope):
        top = self.index.search_vectors(self.embedder.embed_query(question), 3, scope)
        passages = self.index.passages(top)
        if self.new_prompt:
            return record(write_answer(question, passages, self.complete))
        context = "\n\n".join(p.text for p in passages)
        reply = self.complete(
            [
                {"role": "system", "content": LANGCHAIN_PROMPT.format(context=context)},
                {"role": "user", "content": question},
            ]
        ).strip()
        return {
            "answer": reply,
            "refused": bool(REFUSAL.search(reply)),
            "context": [p.text for p in passages],
        }


class Current:
    def __init__(self, retriever, complete, max_chars, followups=0):
        self.retriever, self.complete = retriever, complete
        self.max_chars, self.followups = max_chars, followups

    def __call__(self, question, scope):
        def search(query, budget=self.max_chars // 2):
            return fit(self.retriever.search(query, scope), budget)

        answer = write_answer(
            question, search(question, self.max_chars), self.complete, search, self.followups
        )
        return record(answer)


def record(answer) -> dict:
    return {
        "answer": answer.text if answer.found else NOT_FOUND,
        "refused": not answer.found,
        "context": [p.text for p in answer.passages],
        "cited": [p.text for _, p in answer.sources],
        "warnings": answer.warnings,
        "searches": answer.searches,
    }


def grade(question: data.Question, result: dict) -> dict:
    """Scores for one answer. A refusal counts as the answer 'Unanswerable'."""
    text = "Unanswerable" if result["refused"] else strip_citations(result["answer"])
    scores = {
        "f1": max(answer_f1(text, reference) for reference in question.answers),
        "refused": float(result["refused"]),
    }
    marked = [e for e in question.evidence if e]
    if marked:
        scores["evidence"] = max(covered(e, result["context"]) for e in marked)
    if marked and result.get("cited"):
        everything = [p for e in marked for p in e]
        hits = [covered_any(everything, passage) for passage in result["cited"]]
        scores["citation_hit"] = sum(hits) / len(hits)
    return scores


def covered_any(evidence: list[str], passage: str) -> bool:
    return any(covered([paragraph], [passage]) > 0 for paragraph in evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--papers", type=int)
    parser.add_argument("--questions", type=int, default=120, help="random sample size")
    parser.add_argument("--systems", nargs="+", default=SYSTEMS, choices=SYSTEMS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    settings = Settings.from_env()
    embedder = make_embedder(settings.embedding_model, settings.dtype)
    complete = chat_model(settings)
    documents, questions = data.qasper(args.split, args.papers)
    questions = random.Random(1).sample(questions, min(args.questions, len(questions)))

    log = args.out.with_suffix(".answers.jsonl")
    done = {}
    if log.exists():  # a stopped run picks up where it left off
        for line in log.read_text().splitlines():
            row = json.loads(line)
            done[row["system"], row["id"]] = row
    args.out.parent.mkdir(parents=True, exist_ok=True)

    systems = {}
    if {"original", "original-prompted"} & set(args.systems):
        index = build_index(documents, embedder, "original")
        for name in ("original", "original-prompted"):
            if name in args.systems:
                system = Original(index, embedder, complete, new_prompt=name != "original")
                systems[name] = (index, system)
    if {"current", "followups"} & set(args.systems):
        reranker = make_reranker(settings.reranker_model, settings.dtype)
        index = build_index(documents, embedder, "sections", settings.chunk_words)
        retriever = Retriever(index, embedder, reranker, settings.candidates, settings.rerank_top)
        for name, rounds in (("current", 0), ("followups", 2)):
            if name in args.systems:
                system = Current(retriever, complete, settings.context_chars, rounds)
                systems[name] = (index, system)

    with log.open("a") as file:
        for count, question in enumerate(questions, 1):
            for name, (index, system) in systems.items():
                if (name, question.id) in done:
                    continue
                scope = [p.id for p in index.papers() if p.path == question.paper]
                start = time.time()
                result = system(question.text, scope)
                row = {"system": name, "id": question.id, "question": question.text}
                row |= result | {"seconds": round(time.time() - start, 1)}
                done[name, question.id] = row
                file.write(json.dumps(row) + "\n")
                file.flush()
            print(f"{count}/{len(questions)}", flush=True)

    report = summarise(questions, done, list(systems))
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def summarise(questions, done, systems) -> dict:
    report = {"questions": len(questions)}
    for name in systems:
        graded = [(q, grade(q, done[name, q.id])) for q in questions]
        metrics = {
            "answer_f1": [(q, g["f1"]) for q, g in graded],
            "answer_f1_answerable": [(q, g["f1"]) for q, g in graded if not q.unanswerable],
            "refused_unanswerable": [(q, g["refused"]) for q, g in graded if q.unanswerable],
            "refused_answerable": [(q, g["refused"]) for q, g in graded if not q.unanswerable],
            "evidence_in_context": [(q, g["evidence"]) for q, g in graded if "evidence" in g],
            "citation_hit": [(q, g["citation_hit"]) for q, g in graded if "citation_hit" in g],
        }
        report[name] = {}
        for metric, pairs in metrics.items():
            if not pairs:
                continue
            values = [value for _, value in pairs]
            low, high = interval(values, [q.paper for q, _ in pairs])
            report[name][metric] = {
                "mean": sum(values) / len(values), "low": low, "high": high, "n": len(values),
            }  # fmt: skip
    return report


if __name__ == "__main__":
    main()
