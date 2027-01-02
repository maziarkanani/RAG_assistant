import pytest

from rag_assistant.answering import check, write_answer
from rag_assistant.index import Passage


def passage(text, id=1):
    return Passage(id, "Paper", "paper.pdf", "Results", 3, 3, text)


PASSAGES = [passage("We used 1,200 songs."), passage("Accuracy was 81.5 percent.", 2)]


def warnings(reply):
    return check("q", reply, PASSAGES, []).warnings


def test_supported_answer_passes():
    answer = check(
        "q", "They used 1200 songs [1]. Accuracy reached 81.5 percent. [2]", PASSAGES, []
    )
    assert answer.found and answer.cited == [1, 2] and answer.warnings == []
    assert answer.sources[0][1].source == "Paper | Results, p. 3"


def test_citation_to_a_missing_passage_is_removed():
    answer = check("q", "They used 1,200 songs [1, 7].", PASSAGES, [])
    assert answer.text == "They used 1,200 songs [1]."
    assert "passage 7" in answer.warnings[0]


def test_wrong_figure_is_flagged():
    assert "85 is not in" in warnings("Accuracy was 85 percent [2].")[0]
    # right figure, wrong passage
    assert "81.5 is not in" in warnings("Accuracy was 81.5 percent [1].")[0]


def test_uncited_sentence_is_flagged():
    assert warnings("They used 1,200 songs [1]. This is a very large number.") == [
        "No citation: This is a very large number."
    ]


@pytest.mark.parametrize("reply", ["NOT FOUND", "Not found.", "", "<think>hm</think>NOT FOUND"])
def test_no_answer(reply):
    answer = write_answer("q", PASSAGES, lambda messages: reply)
    assert not answer.found and answer.text == ""


def test_citations_without_words_are_no_answer():
    answer = check("q", "[1][2]", PASSAGES, [])
    assert not answer.found and "without writing" in answer.warnings[0]


def test_the_words_not_found_inside_an_answer():
    assert check("q", "Errors were not found in the 1,200 songs [1].", PASSAGES, []).found


def test_no_passages_means_no_model_call():
    def fail(messages):
        raise AssertionError("called")

    assert not write_answer("q", [], fail).found


def test_follow_up_search():
    replies = iter(["SEARCH: number of songs", "There were 1,200 songs [2]."])
    asked = []

    def search(query):
        asked.append(query)
        return [PASSAGES[0], PASSAGES[1]]

    answer = write_answer("q", [PASSAGES[1]], lambda m: next(replies), search, followups=1)
    assert asked == answer.searches == ["number of songs"]
    assert answer.sources == [(2, PASSAGES[0])]


def test_follow_ups_are_limited():
    answer = write_answer("q", PASSAGES, lambda m: "SEARCH: more", lambda q: [], followups=2)
    assert answer.searches == ["more", "more"] and not answer.found
