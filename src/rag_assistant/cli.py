import json
from pathlib import Path
from typing import Annotated

import typer

from .assistant import Assistant
from .config import Settings

app = typer.Typer(help="Ask questions about a folder of research papers.", no_args_is_help=True)

IndexPath = Annotated[str | None, typer.Option("--index", help="Index file to use.")]
PaperName = Annotated[
    str | None, typer.Option("--paper", "-p", help="Part of a title or file name to search in.")
]


def open_assistant(index: str | None, must_exist: bool = True) -> Assistant:
    settings = Settings.from_env(index_path=index)
    if must_exist and not Path(settings.index_path).exists():
        typer.echo(
            f"{settings.index_path} does not exist. Run `rag index <folder>` first.", err=True
        )
        raise typer.Exit(1)
    return Assistant(settings)


@app.command()
def index(path: Path, index: IndexPath = None):
    """Add a PDF, Markdown or text file, or a folder of them."""
    if not path.exists():
        typer.echo(f"{path} does not exist.", err=True)
        raise typer.Exit(1)
    assistant = open_assistant(index, must_exist=False)
    changed = assistant.add(path, report=typer.echo)
    typer.echo(f"{changed} added or updated, {len(assistant.papers())} papers in the index")


@app.command()
def ask(
    question: str,
    paper: PaperName = None,
    index: IndexPath = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the answer as JSON.")] = False,
):
    """Answer a question, with the passages behind the answer."""
    assistant = open_assistant(index)
    try:
        answer = assistant.ask(question, paper)
    except LookupError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from None
    if as_json:
        sources = [
            {"number": n, "paper": p.paper, "path": p.path, "section": p.section,
             "pages": [p.first_page, p.last_page], "text": p.text}
            for n, p in answer.sources
        ]  # fmt: skip
        typer.echo(
            json.dumps(
                {"found": answer.found, "answer": answer.text, "sources": sources,
                 "warnings": answer.warnings, "searches": answer.searches},
                indent=2, ensure_ascii=False,
            )
        )  # fmt: skip
        return
    if not answer.found:
        typer.echo("The papers do not seem to answer this.")
        return
    typer.echo(answer.text + "\n")
    for number, passage in answer.sources:
        typer.echo(f"[{number}] {passage.heading}, {passage.pages}")
    for warning in answer.warnings:
        typer.secho(f"Check: {warning}", fg="yellow")


@app.command()
def search(query: str, paper: PaperName = None, index: IndexPath = None, limit: int = 5):
    """Show the best passages without calling a language model."""
    assistant = open_assistant(index)
    try:
        passages = assistant.search(query, paper)[:limit]
    except LookupError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from None
    for passage in passages:
        typer.secho(f"{passage.score:.3f}  {passage.heading}, {passage.pages}", bold=True)
        typer.echo(passage.text + "\n")


@app.command()
def papers(index: IndexPath = None):
    """List the indexed papers."""
    for paper in open_assistant(index).papers():
        typer.echo(f"{paper.passages:5}  {paper.title}  ({Path(paper.path).name})")


if __name__ == "__main__":
    app()
