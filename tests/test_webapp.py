from pathlib import Path

import pytest

testing = pytest.importorskip("streamlit.testing.v1")
PAGE = Path(__file__).parents[1] / "src/rag_assistant/webapp.py"


@pytest.fixture
def page(make_assistant, monkeypatch):
    import streamlit

    import rag_assistant

    streamlit.cache_resource.clear()
    assistant = make_assistant(llm=lambda messages: "They filmed 43 hives [1].")
    monkeypatch.setattr(rag_assistant, "Assistant", lambda settings: assistant)
    return assistant, testing.AppTest.from_file(str(PAGE))


def test_empty_index(page):
    _, app = page
    app.run()
    assert not app.exception
    assert app.chat_input[0].disabled


def test_question_shows_answer_source_and_warning(page, folder):
    assistant, app = page
    assistant.add(folder)
    app.run().chat_input[0].set_value("How many hives were filmed?").run()
    assert not app.exception
    assert any("43 hives" in m.value for m in app.markdown)
    assert "43 is not in the cited passage" in app.warning[0].value
    assert app.expander[0].label.startswith("[1] Waggle dances | Method")
