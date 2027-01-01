import json

import pytest
from typer.testing import CliRunner

from rag_assistant import cli

runner = CliRunner()


@pytest.fixture
def rag(make_assistant, monkeypatch, tmp_path):
    assistant = make_assistant(llm=lambda messages: "They filmed 42 hives [1].")
    monkeypatch.setattr(cli, "Assistant", lambda settings: assistant)
    return lambda *args: runner.invoke(cli.app, [*args, "--index", assistant.settings.index_path])


def test_index_then_ask(rag, folder):
    assert "2 added or updated" in rag("index", str(folder)).output
    result = json.loads(rag("ask", "How many hives were filmed?", "--json").output)
    assert result["answer"] == "They filmed 42 hives [1]."
    assert result["sources"][0]["section"] == "Method"
    assert result["warnings"] == []


def test_asking_before_indexing(rag):
    result = rag("ask", "Anything?")
    assert result.exit_code == 1 and "rag index" in result.output


def test_unknown_paper(rag, folder):
    rag("index", str(folder))
    assert rag("search", "hives", "--paper", "volcano").exit_code == 1
