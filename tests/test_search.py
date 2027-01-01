import pytest

from rag_assistant.index import Index
from rag_assistant.retrieval import fit, fuse


def test_fusion_rewards_agreement():
    assert [i for i, _ in fuse([[1, 2, 3], [4, 2, 5]])][0] == 2


def test_search_finds_the_passage(make_assistant, folder):
    assistant = make_assistant()
    assistant.add(folder)
    best = assistant.search("How many hives were filmed?")[0]
    assert (best.paper, best.section) == ("Waggle dances", "Method")


def test_search_in_one_paper(make_assistant, folder):
    assistant = make_assistant()
    assistant.add(folder)
    assert {p.paper for p in assistant.search("hives", paper="basalt")} == {"Basalt columns"}
    with pytest.raises(LookupError):
        assistant.search("hives", paper="volcano")


@pytest.mark.parametrize("query", ['"quoted" AND (x*', "C++ -- NEAR", "???", ""])
def test_odd_queries_do_not_break_the_keyword_search(make_assistant, folder, query):
    assistant = make_assistant()
    assistant.add(folder)
    assistant.index.search_words(query, 5)


def test_index_follows_the_folder(make_assistant, folder):
    assistant = make_assistant()
    assert assistant.add(folder) == 2
    assert assistant.add(folder) == 0

    (folder / "bees.md").write_text("# Waggle dances\n\nWe filmed wasps instead.\n")
    (folder / "rocks.md").unlink()
    assert assistant.add(folder) == 1
    assert [p.title for p in assistant.papers()] == ["Waggle dances"]
    assert len(assistant.index) == 1
    assert assistant.index.search_words("hives", 5) == []
    assert "wasps" in assistant.search("wasps")[0].text


def test_index_survives_a_restart(make_assistant, folder):
    make_assistant().add(folder)
    assert len(make_assistant().papers()) == 2


def test_index_refuses_another_embedding_model(tmp_path):
    Index(tmp_path / "i.sqlite", "one")
    with pytest.raises(ValueError, match="built with one"):
        Index(tmp_path / "i.sqlite", "two")


def test_broken_file_is_reported_and_skipped(make_assistant, folder):
    (folder / "broken.pdf").write_bytes(b"not a pdf")
    lines = []
    assert make_assistant().add(folder, report=lines.append) == 2
    assert any(line.startswith("failed") and "broken.pdf" in line for line in lines)


def test_fit_keeps_at_least_one_passage(make_assistant, folder):
    assistant = make_assistant()
    assistant.add(folder)
    passages = assistant.search("hives")
    assert len(fit(passages, 1)) == 1
    assert sum(len(p.text) for p in fit(passages, 100)) <= 100
