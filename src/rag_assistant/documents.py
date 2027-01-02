"""Reading papers into paragraphs that know their section and page."""

import hashlib
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

SUFFIXES = {".pdf", ".md", ".txt"}

NUMBERED = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2}){0,3}\.?|[IVX]{1,5}\.|[A-Z]\.)\s+[A-Z]")
COMMON_HEADINGS = {
    "abstract", "introduction", "background", "related work", "method", "methods",
    "methodology", "experiments", "results", "discussion", "conclusion", "conclusions",
    "limitations", "acknowledgements", "acknowledgments", "references", "bibliography",
}  # fmt: skip
LIGATURES = str.maketrans({"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "\u00ad": ""})

# LaTeX PDFs often store an accented letter as the accent followed by the plain letter.
ACCENTS = {
    "`": "\u0300", "´": "\u0301", "ˆ": "\u0302", "˜": "\u0303", "¯": "\u0304",
    "˘": "\u0306", "˙": "\u0307", "¨": "\u0308", "ˇ": "\u030c",
}  # fmt: skip
SPLIT_ACCENT = re.compile(f"([{''.join(ACCENTS)}]) ?([A-Za-zı])")
DOT_LEADERS = re.compile(r"(?:\. ?){4,}\s*\d*$")


@dataclass
class Paragraph:
    text: str
    section: str = ""
    page: int = 0  # 0 for formats without pages


@dataclass
class Document:
    title: str
    paragraphs: list[Paragraph] = field(default_factory=list)


def find_files(path: str | Path) -> list[Path]:
    path = Path(path)
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES)


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: str | Path) -> Document:
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        return load_pdf(path)
    return load_text(path)


def load_text(path: Path) -> Document:
    """Markdown or plain text: '#' lines are headings, blank lines separate paragraphs."""
    title, section, paragraphs = "", "", []
    for block in re.split(r"\n\s*\n|\n(?=#)", path.read_text(encoding="utf-8", errors="replace")):
        block = block.strip()
        heading = re.match(r"(#{1,6})\s+(.*)", block)
        if heading:
            name = heading.group(2).strip()
            if heading.group(1) == "#" and not title:
                title = name
            else:
                section = name
            block = block[heading.end() :].strip()
        if block:
            paragraphs.append(Paragraph(" ".join(block.split()), section))
    return Document(title or path.stem, paragraphs)


@dataclass
class _Line:
    text: str
    size: float
    bold: bool
    page: int
    top: float  # distance from the bottom of the page, as a share of its height
    block: int


def load_pdf(path: Path) -> Document:
    lines = _drop_running_lines(_pdf_lines(path))
    if not lines:
        raise ValueError(f"{path.name} has no text layer; run it through OCR first")

    sizes = Counter()
    for line in lines:
        sizes[round(line.size, 1)] += len(line.text)
    body = sizes.most_common(1)[0][0]
    title = _pdf_title(lines, body) or path.stem

    paragraphs: list[Paragraph] = []
    section, current, block = "", [], None

    def flush():
        if current:
            text = _join_lines([line.text for line in current])
            if len(text) > 1:
                paragraphs.append(Paragraph(text, section, current[0].page))
            current.clear()

    previous = None  # the last line, if it was a heading
    for line in lines:
        if _is_heading(line, body):
            flush()
            if line.text not in title:
                wrapped = previous and previous.block == line.block and previous.size == line.size
                section = _join_lines([section, line.text]) if wrapped else line.text
                previous = line
            block = line.block
            continue
        previous = None
        if line.block != block:
            # A block that stops mid-sentence continues in the next column or page.
            if current and re.search(r"[.!?:][\"')\]]*$", current[-1].text):
                flush()
            block = line.block
        current.append(line)
    flush()
    return Document(title, paragraphs)


def _pdf_lines(path: Path) -> list[_Line]:
    from pdfminer.high_level import extract_pages
    from pdfminer.layout import LTChar, LTTextContainer, LTTextLine

    lines, block = [], 0
    for page_number, page in enumerate(extract_pages(str(path)), start=1):
        for box in page:
            if not isinstance(box, LTTextContainer):
                continue
            block += 1
            for item in box:
                if not isinstance(item, LTTextLine):
                    continue
                text = clean_text(item.get_text())
                chars = [c for c in item if isinstance(c, LTChar)]
                if not text or not chars or DOT_LEADERS.search(text):
                    continue
                size = sorted(c.size for c in chars)[len(chars) // 2]
                bold = sum("bold" in c.fontname.lower() for c in chars) > len(chars) / 2
                lines.append(_Line(text, size, bold, page_number, item.y0 / page.height, block))
    return lines


def clean_text(text: str) -> str:
    def accent(match: re.Match) -> str:
        letter = match.group(2).replace("ı", "i")
        return unicodedata.normalize("NFC", letter + ACCENTS[match.group(1)])

    return " ".join(SPLIT_ACCENT.sub(accent, text.translate(LIGATURES)).split())


def _drop_running_lines(lines: list[_Line]) -> list[_Line]:
    """Remove page numbers, and headers or footers repeated over several pages."""
    pages = max((line.page for line in lines), default=0)

    def key(line):
        return re.sub(r"\d+", "#", line.text)

    def in_margin(line):
        return line.top > 0.9 or line.top < 0.1

    seen = Counter(key(line) for line in lines if in_margin(line))
    repeated = {k for k, n in seen.items() if n >= max(3, pages / 4)}
    return [
        line
        for line in lines
        if not (in_margin(line) and (key(line) in repeated or line.text.isdigit()))
    ]


def _pdf_title(lines: list[_Line], body: float) -> str:
    """The largest text on the first page that has any real text."""
    first = [line for line in lines if line.page == lines[0].page and len(line.text) > 3]
    largest = max((line.size for line in first), default=0)
    if largest < body * 1.15:
        return ""
    return _join_lines([line.text for line in first if line.size > largest * 0.97])[:300]


def _is_heading(line: _Line, body: float) -> bool:
    text = line.text
    if len(text) > 120 or not re.search(r"[A-Za-z]{2}", text):
        return False
    if text.lower().strip(" .:") in COMMON_HEADINGS:
        return True
    if text.endswith((".", ",", ";")):
        return False
    larger = line.size > body * 1.1
    return larger or (line.bold and bool(NUMBERED.match(text)))


def _join_lines(lines: list[str]) -> str:
    text = ""
    for line in lines:
        if re.search(r"[a-z]-$", text) and line[:1].islower():
            text = text[:-1] + line
        else:
            text = f"{text} {line}" if text else line
    return text
