from collections.abc import Callable
from functools import cached_property
from pathlib import Path

from .answering import Answer, Messages, write_answer
from .chunking import chunk_document, heading
from .config import Settings
from .documents import file_digest, find_files, load
from .index import Index, Paper, Passage
from .models import make_embedder, make_reranker
from .retrieval import Retriever, fit


class Assistant:
    """Index papers and ask questions about them.

    >>> assistant = Assistant()
    >>> assistant.add("data")
    >>> print(assistant.ask("Which datasets were used?").text)
    """

    def __init__(self, settings: Settings | None = None, *, embedder=None, reranker=None, llm=None):
        self.settings = settings or Settings.from_env()
        if embedder is not None:
            self.embedder = embedder
        if reranker is not None:
            self.reranker = reranker
        if llm is not None:
            self.complete = llm

    @cached_property
    def embedder(self):
        return make_embedder(self.settings.embedding_model, self.settings.dtype)

    @cached_property
    def reranker(self):
        return make_reranker(self.settings.reranker_model, self.settings.dtype)

    @cached_property
    def index(self) -> Index:
        return Index(self.settings.index_path, self.settings.embedding_model)

    @cached_property
    def retriever(self) -> Retriever:
        return Retriever(
            self.index,
            self.embedder,
            self.reranker,
            self.settings.candidates,
            self.settings.rerank_top,
        )

    @cached_property
    def complete(self) -> Callable[[Messages], str]:
        return chat_model(self.settings)

    def add(self, path: str | Path, report: Callable[[str], None] = lambda line: None) -> int:
        """Index a file or a folder, skipping files that have not changed.

        Files that have disappeared from the folder are dropped from the index.
        Returns how many papers were added or updated.
        """
        root = Path(path).resolve()
        if not root.exists():
            raise FileNotFoundError(path)
        known = {p.path: p.digest for p in self.index.papers()}
        files = find_files(root)
        for old in set(known) - {str(f) for f in files}:
            if root in Path(old).parents:
                self.index.remove(old)
                report(f"removed  {Path(old).name}")

        changed = 0
        for file in files:
            digest = file_digest(file)
            if known.get(str(file)) == digest:
                report(f"same     {file.name}")
                continue
            try:
                document = load(file)
            except Exception as error:  # one broken PDF should not stop the rest
                report(f"failed   {file.name}: {error}")
                continue
            chunks = chunk_document(document, self.settings.chunk_words)
            if not chunks:
                report(f"failed   {file.name}: no text found")
                continue
            vectors = self.embedder.embed_passages(
                [f"{heading(document.title, c.section)}\n{c.text}" for c in chunks]
            )
            self.index.add(str(file), digest, document.title, chunks, vectors)
            changed += 1
            report(f"indexed  {file.name}: {len(chunks)} passages")
        return changed

    def papers(self) -> list[Paper]:
        return self.index.papers()

    def search(self, query: str, paper: str | None = None) -> list[Passage]:
        """Passages from best to worst. `paper` is part of a title or file name."""
        scope = None
        if paper:
            scope = self.index.find_papers(paper)
            if not scope:
                raise LookupError(f"no indexed paper matches {paper!r}")
        return self.retriever.search(query, scope)

    def ask(self, question: str, paper: str | None = None) -> Answer:
        budget = self.settings.context_chars
        return write_answer(
            question,
            fit(self.search(question, paper), budget),
            self.complete,
            search=lambda query: fit(self.search(query, paper), budget // 2),
            followups=self.settings.followups,
        )


def chat_model(settings: Settings) -> Callable[[Messages], str]:
    from openai import OpenAI

    options = {}
    if settings.llm_base_url:
        # Local servers ignore the key, but the client insists on one.
        options = {"base_url": settings.llm_base_url, "api_key": settings.llm_api_key or "none"}
    elif settings.llm_api_key:
        options = {"api_key": settings.llm_api_key}
    client = OpenAI(**options)
    extra = {"temperature": float(settings.llm_temperature)} if settings.llm_temperature else {}

    def complete(messages: Messages) -> str:
        reply = client.chat.completions.create(model=settings.llm_model, messages=messages, **extra)
        return reply.choices[0].message.content or ""

    return complete
