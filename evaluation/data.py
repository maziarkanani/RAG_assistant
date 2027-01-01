"""QASPER and SciFact, downloaded from the Allen Institute for AI on first use."""

import io
import json
import os
import random
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from rag_assistant.documents import Document, Paragraph

FOLDER = Path(os.environ.get("RAG_EVAL_DATA", Path(__file__).parent / "data"))
QASPER = "https://qasper-dataset.s3.us-west-2.amazonaws.com/"
ARCHIVES = {
    "qasper-dev-v0.3.json": QASPER + "qasper-train-dev-v0.3.tgz",
    "qasper-test-v0.3.json": QASPER + "qasper-test-and-evaluator-v0.3.tgz",
    "data/corpus.jsonl": "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz",
    "data/claims_dev.jsonl": "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz",
}


def fetch(name: str) -> Path:
    target = FOLDER / Path(name).name
    if not target.exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        print(f"downloading {ARCHIVES[name]}")
        with urllib.request.urlopen(ARCHIVES[name]) as reply:
            archive = tarfile.open(fileobj=io.BytesIO(reply.read()))
        target.write_bytes(archive.extractfile(name).read())
    return target


@dataclass
class Question:
    id: str
    paper: str
    text: str
    # One entry per annotator: the answer, and the paragraphs marked as evidence for it.
    answers: list[str]
    evidence: list[list[str]]

    @property
    def unanswerable(self) -> bool:
        """Most annotators found no answer in the paper."""
        return sum(a == "Unanswerable" for a in self.answers) * 2 > len(self.answers)


def squeeze(text: str) -> str:
    return " ".join(text.split())


def qasper(split: str, papers: int | None = None, seed: int = 0):
    """Papers as documents, and their questions. `papers` draws a fixed random sample."""
    data = json.loads(fetch(f"qasper-{split}-v0.3.json").read_text())
    names = sorted(data)
    if papers:
        names = sorted(random.Random(seed).sample(names, papers))
    documents, questions = {}, []
    for name in names:
        paper = data[name]
        paragraphs = [Paragraph(squeeze(paper["abstract"]), "Abstract")]
        for section in paper["full_text"]:
            title = (section["section_name"] or "").replace(" ::: ", " > ")
            paragraphs += [Paragraph(squeeze(p), title) for p in section["paragraphs"]]
        paragraphs = [p for p in paragraphs if p.text]
        documents[name] = Document(squeeze(paper["title"]), paragraphs)
        known = {p.text for p in paragraphs}
        for item in paper["qas"]:
            answers, evidence = [], []
            for annotation in item["answers"]:
                answer = annotation["answer"]
                answers.append(answer_text(answer))
                # Tables and figures are not part of the text, so they cannot be found.
                evidence.append([t for e in answer["evidence"] if (t := squeeze(e)) in known])
            questions.append(
                Question(item["question_id"], name, squeeze(item["question"]), answers, evidence)
            )
    return documents, questions


def answer_text(answer: dict) -> str:
    """The reference string, as in the official QASPER evaluator."""
    if answer["unanswerable"]:
        return "Unanswerable"
    if answer["extractive_spans"]:
        return ", ".join(answer["extractive_spans"])
    if answer["free_form_answer"]:
        return answer["free_form_answer"]
    return "Yes" if answer["yes_no"] else "No"


def scifact():
    """Abstracts, and the 300 claims that BEIR uses as its test set with the cited papers."""
    documents = {}
    for line in fetch("data/corpus.jsonl").read_text().splitlines():
        item = json.loads(line)
        documents[item["doc_id"]] = (item["title"], " ".join(s.strip() for s in item["abstract"]))
    claims = [json.loads(line) for line in fetch("data/claims_dev.jsonl").read_text().splitlines()]
    return documents, [(c["claim"], set(c["cited_doc_ids"])) for c in claims]
