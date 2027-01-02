import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas

from rag_assistant.documents import clean_text, load


def write_pdf(path, pages):
    """pages: for each page, a list of (x, y, font, size, lines)."""
    canvas = Canvas(str(path), pagesize=A4)
    for blocks in pages:
        for x, y, font, size, lines in blocks:
            canvas.setFont(font, size)
            for i, line in enumerate(lines):
                canvas.drawString(x, y - i * size * 1.2, line)
        canvas.showPage()
    canvas.save()


@pytest.fixture
def two_columns(tmp_path):
    path = tmp_path / "paper.pdf"
    header = (60, 815, "Times-Roman", 8, ["Journal of Examples"])
    write_pdf(
        path,
        [
            [
                header,
                (150, 760, "Times-Bold", 18, ["A Study of Small Things"]),
                (60, 700, "Times-Bold", 12, ["1 Introduction"]),
                (60, 670, "Times-Roman", 10, ["Small things are often over-", "looked by the"]),
                (320, 700, "Times-Roman", 10, ["people who study them.", "We do not."]),
                (290, 30, "Times-Roman", 8, ["1"]),
            ],
            [
                header,
                (60, 700, "Times-Bold", 12, ["2 Method"]),
                (60, 670, "Times-Roman", 10, ["We used a ruler and a great deal of", "patience."]),
                (290, 30, "Times-Roman", 8, ["2"]),
            ],
            [header, (60, 700, "Times-Roman", 10, ["Nothing was larger than a pea."])],
        ],
    )
    return path


def test_pdf_structure(two_columns):
    document = load(two_columns)
    assert document.title == "A Study of Small Things"
    first, *_, last = document.paragraphs
    assert first.section == "1 Introduction"
    assert first.text == (
        "Small things are often overlooked by the people who study them. We do not."
    )
    assert (last.section, last.page) == ("2 Method", 3)


def test_pdf_running_lines_are_dropped(two_columns):
    text = " ".join(p.text for p in load(two_columns).paragraphs)
    assert "Journal of Examples" not in text
    assert not any(p.text.isdigit() for p in load(two_columns).paragraphs)


def test_wrapped_heading_and_contents_lines(tmp_path):
    path = tmp_path / "long.pdf"
    body = ("Times-Roman", 10)
    heading = ["3 A Heading That Is Too Long", "for One Line"]
    write_pdf(
        path,
        [
            [
                (60, 790, "Times-Bold", 18, ["Title"]),
                (60, 750, *body, ["2 Something . . . . . . . . . . 7"]),
                (60, 700, "Times-Bold", 14, heading),
                (60, 640, *body, ["The text under the heading goes on", "for some time."]),
            ]
        ],
    )
    (paragraph,) = load(path).paragraphs
    assert paragraph.section == " ".join(heading)


def test_accents_and_ligatures():
    assert clean_text("dastg¯ah, M¯ırz¯a, ﬁddle") == "dastgāh, Mīrzā, fiddle"


def test_scanned_pdf_is_refused(tmp_path):
    write_pdf(tmp_path / "scan.pdf", [[]])
    with pytest.raises(ValueError, match="no text layer"):
        load(tmp_path / "scan.pdf")


def test_markdown_sections(folder):
    document = load(folder / "bees.md")
    assert document.title == "Waggle dances"
    assert [p.section for p in document.paragraphs] == ["Method", "Results"]
