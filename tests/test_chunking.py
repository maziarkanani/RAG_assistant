from rag_assistant.chunking import chunk_document, split_long
from rag_assistant.documents import Document, Paragraph


def words(n, start=0):
    return " ".join(f"w{i}" for i in range(start, start + n))


def test_passages_stay_inside_a_section():
    document = Document("T", [Paragraph("a b", "One", 1), Paragraph("c d", "Two", 1)])
    assert [(c.section, c.text) for c in chunk_document(document)] == [
        ("One", "a b"),
        ("Two", "c d"),
    ]


def test_short_paragraphs_are_packed_and_pages_kept():
    document = Document("T", [Paragraph(words(40), "S", page) for page in (1, 2, 3)])
    chunks = chunk_document(document, max_words=100)
    assert [(c.first_page, c.last_page) for c in chunks] == [(1, 2), (3, 3)]


def test_references_are_left_out():
    document = Document("T", [Paragraph("text", "1 Intro"), Paragraph("Smith", "7. References")])
    assert [c.text for c in chunk_document(document)] == ["text"]


def test_long_paragraph_is_cut_at_sentences_without_loss():
    text = " ".join(f"Sentence {i} has exactly six words." for i in range(50))
    pieces = split_long(text, 40)
    assert " ".join(pieces) == text
    assert all(p.endswith(".") and len(p.split()) <= 40 for p in pieces)


def test_text_without_full_stops_is_still_cut():
    pieces = split_long(words(95), 40)
    assert " ".join(pieces) == words(95)
    assert max(len(p.split()) for p in pieces) <= 40
