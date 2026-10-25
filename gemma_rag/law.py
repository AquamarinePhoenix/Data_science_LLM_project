"""Read the Lithuanian Labour Code from a .docx or .pdf file.

The job of this module is to turn a law file into a list of articles:

    Article(number="36", title="Susitarimas dėl išbandymo", text="...", ...)

It also removes amendment notes, page numbers and the approval law that comes
before the Code.  No article count or file name is hard-coded.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

# Superscript digits are used for inserted articles: 72 + 1 = 72¹.
SUPERSCRIPT_DIGITS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")

# A heading looks like "36 straipsnis. Susitarimas dėl išbandymo".
# The number may also be "72¹" (docx) or "72 - 1" / "721" (pdf).
ARTICLE_HEADING = re.compile(
    r"^(\d{1,3}(?:[¹²³⁴⁵⁶⁷⁸⁹]|-\s*\d+)?)\s+straipsnis\s*\.\s*(.*)$"
)

# The line at the top of every file, e.g.
# "Suvestinė redakcija nuo 2026-11-01 iki 2026-12-31".
VERSION_LINE = re.compile(
    r"Suvestinė redakcija nuo (\d{4}-\d{2}-\d{2})"
    r"(?:\s+iki\s+(\d{4}-\d{2}-\d{2}))?"
)

# Lines that introduce amendment history.  They are not part of the law.
NOTE_STARTS = (
    "Straipsnio pakeitimai:",
    "Straipsnio dalies pakeitimai:",
    "Straipsnio punkto pakeitimai:",
    "Straipsnio dalies numeracijos pakeitimas:",
    "Straipsnio punkto numeracijos pakeitimas:",
    "Straipsnio dalies naikinimas:",
    "Straipsnio punkto naikinimas:",
    "Papildyta straipsnio dalimi:",
    "Papildyta straipsnio punktu:",
    "Papildyta punktu:",
    "Pakeistas straipsnio pavadinimas:",
    "Skirsnio naikinimas:",
    "Priedo pakeitimai:",
    "TAR pastaba:",       # most notes use a colon
    "TAR pastaba.",       # one note uses a full stop
)

# Lines inside an amendment block, e.g. "Nr. XIV-1189, 2022-06-28, paskelbta TAR ..."
ACT_LINE = re.compile(
    r"^(Nr\.|Nr\s*,|\d{4}-\d{2}-\d{2}\b|paskelbta TAR|i\. k\.|į\. k\.)"
)

# Part / chapter / section headings.  They are structure, not article text.
# A part or chapter is written with a Roman numeral ("I DALIS", "II SKYRIUS").
# A cross-reference such as "3 dalis);" is ordinary law text, not a heading,
# so an Arabic number is only allowed for a repealed section ("4 skirsnis.").
STRUCTURE_HEADING = re.compile(
    r"^(?:[IVXLCDM]+\s+(?:dalis|skyrius|skirsnis)|\d+\s+skirsnis)\b",
    re.IGNORECASE,
)

# The PDF puts a section heading and its title on one line:
# "ANTRASIS SKIRSNIS PAPILDOMOS DARBO SUTARTIES SĄLYGOS".
ORDINAL_SECTION = re.compile(
    r"^[A-ZĄČĘĖĮŠŲŪŽ]+(?:\s+[A-ZĄČĘĖĮŠŲŪŽ]+)*\s+(?:SKIRSNIS|SKYRIUS|DALIS)\b"
)


# The Code ends with an annex: "Lietuvos Respublikos darbo kodekso priedas".
ANNEX_HEADING = re.compile(
    r"Lietuvos Respublikos\s+darbo kodekso\s+priedas", re.IGNORECASE
)


@dataclass
class Article:
    """One article of the Code."""

    number: str          # e.g. "36" or "72¹"
    title: str           # e.g. "Susitarimas dėl išbandymo"
    text: str            # article body, without amendment notes
    source_file: str     # file name, e.g. "AR_2026-11-01.pdf"
    valid_from: str      # e.g. "2026-11-01"
    valid_to: str        # e.g. "2026-12-31" (may be empty)


@dataclass
class LawDocument:
    """One version of the Code, read from one file."""

    path: Path
    valid_from: str
    valid_to: str
    articles: list[Article]


# ---------------------------------------------------------------------------
# Reading the raw paragraphs
# ---------------------------------------------------------------------------

def _normalise(text: str) -> str:
    """Make one clean line: NFC letters, no non-breaking spaces or newlines.

    Word and PDF can store the same Lithuanian letter in different Unicode
    forms (for example "į" as one letter or as "i" plus a combining mark).
    NFC makes the two files directly comparable.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    return text.strip()


def _run_is_superscript(run) -> bool:
    """True if a Word run is formatted as superscript."""
    if run.font.superscript:
        return True

    # The formatting may also be stored directly in the XML.
    properties = run._element.rPr
    return bool(
        properties is not None
        and properties.vertAlign is not None
        and properties.vertAlign.val == "superscript"
    )


def _read_docx_paragraphs(path: Path) -> list[str]:
    """Read a Word file paragraph by paragraph.

    Word stores superscripts as run formatting, not as text.  We turn a
    superscript "1" into "¹" so article 72¹ does not become article 721.
    """
    import docx

    document = docx.Document(str(path))
    paragraphs = []

    for paragraph in document.paragraphs:
        pieces = []
        for run in paragraph.runs:
            text = run.text
            if _run_is_superscript(run):
                text = text.translate(SUPERSCRIPT_DIGITS)
            pieces.append(text)
        paragraphs.append(_normalise("".join(pieces)))

    return paragraphs


def _line_is_bold(line: dict) -> bool:
    """True if all visible text in a PDF line is bold."""
    spans = [span for span in line["spans"] if span["text"].strip()]
    if not spans:
        return False
    # PyMuPDF flag 16 means bold; the font name is a useful fallback.
    return all(
        (span["flags"] & 16) or ("Bold" in span["font"]) for span in spans
    )


def _span_text(span: dict) -> str:
    """Return a span's text, turning PDF superscripts into ¹, ², ..."""
    text = span["text"]
    # PyMuPDF flag 1 means superscript.  This is how "72" + "1" becomes "72¹".
    if span["flags"] & 1:
        text = text.translate(SUPERSCRIPT_DIGITS)
    return text


def _merge_split_headings(
    lines: list[tuple[str, bool]],
) -> list[tuple[str, bool]]:
    """Join headings that the PDF split into one word per line.

    A few headings look like this in the PDF:

        84
        straipsnis.
        Pameistrystės
        darbo
        ...

    The bare "84" would otherwise be mistaken for a page number.
    """
    merged: list[tuple[str, bool]] = []
    index = 0

    while index < len(lines):
        text, bold = lines[index]
        next_text = lines[index + 1][0] if index + 1 < len(lines) else ""

        if re.fullmatch(r"\d{1,3}", text) and re.match(
            r"^straipsnis\s*\.", next_text
        ):
            parts = [text, next_text]
            index += 2

            # The title continues until the body starts with "1. ".
            while index < len(lines):
                word = lines[index][0]
                if (
                    not word
                    or re.match(r"^\d+[\.\)]\s", word)
                    or is_note_header(word)
                    or is_act_line(word)
                    or ARTICLE_HEADING.match(word)
                ):
                    break
                parts.append(word)
                index += 1

            merged.append((_normalise(" ".join(parts)), True))
        else:
            merged.append((text, bold))
            index += 1

    return merged


def _read_pdf_paragraphs(path: Path) -> list[str]:
    """Read a PDF and rebuild paragraphs from its hard-wrapped lines.

    Difficulties handled here:
    - every line is hard-wrapped, so lines of one paragraph must be joined;
    - each page has a lone page number (for example "21") in the text;
    - article headings are bold and must not be joined with the body below.

    PyMuPDF gives us the lines with their font information.  A change from
    bold to normal text (or the other way round) starts a new paragraph, just
    like a blank line, a page number or a new article heading.
    """
    import pymupdf

    document = pymupdf.open(str(path))

    # First collect every line together with its bold/normal information.
    lines: list[tuple[str, bool]] = []
    for page in document:
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                text = _normalise("".join(_span_text(span) for span in line["spans"]))
                lines.append((text, _line_is_bold(line)))
        lines.append(("", False))   # page break

    lines = _merge_split_headings(lines)

    paragraphs: list[str] = []
    current: list[str] = []
    current_bold: bool | None = None
    previous_was_act = False
    previous_was_note = False

    def finish_paragraph() -> None:
        nonlocal current, current_bold
        if current:
            paragraphs.append(_normalise(" ".join(current)))
        current = []
        current_bold = None

    for text, bold in lines:
        if not text or re.fullmatch(r"\d{1,3}", text):
            # Blank line or a lone page number: end the paragraph.
            finish_paragraph()
            previous_was_act = False
            previous_was_note = False
            continue

        is_heading = bool(ARTICLE_HEADING.match(text))
        note_line = is_note_header(text)
        # "TAR pastaba" may run over several lines; it is not a short
        # note header whose next line is already law text.
        short_note = note_line and not text.startswith(
            ("TAR pastaba:", "TAR pastaba.")
        )

        starts_new = False
        if not current:
            starts_new = False
        elif bold != current_bold:
            # A heading (bold) ends before normal body text.
            starts_new = True
        elif is_heading or note_line or is_act_line(text):
            starts_new = True
        elif is_structure_heading(text):
            starts_new = True
        elif previous_was_act or previous_was_note:
            starts_new = True
        elif re.match(r"^\d+[\.\)]\s", text):
            # "1. ...", "2) ..." start a new legal paragraph.
            starts_new = True
        elif current and ARTICLE_HEADING.match(current[0]) and not bold:
            # A non-bold heading: only lowercase lines continue a title.
            starts_new = not text[:1].islower()

        if starts_new:
            finish_paragraph()

        current.append(text)
        if current_bold is None:
            current_bold = bold
        previous_was_act = is_act_line(text)
        previous_was_note = short_note

    finish_paragraph()
    return paragraphs


# ---------------------------------------------------------------------------
# Small cleaning helpers
# ---------------------------------------------------------------------------

def normalise_article_number(number: str) -> str:
    """Normalise "72 - 1" to "72¹" and remove spaces."""
    number = re.sub(r"\s+", "", number)
    number = re.sub(r"-1$", "¹", number)
    return number


def is_note_header(text: str) -> bool:
    """True for a line such as "Straipsnio dalies pakeitimai:"."""
    return text.startswith(NOTE_STARTS)


def is_act_line(text: str) -> bool:
    """True for an amendment-act line inside a note block."""
    return bool(ACT_LINE.match(text))


def clean_body(paragraphs: list[str]) -> str:
    """Join the useful paragraphs of an article and drop amendment notes.

    Paragraphs are kept on separate lines.  This later lets the chunker split
    long articles at natural legal-paragraph boundaries, not in the middle of
    a rule.
    """
    cleaned = []
    skipping_note = False

    for paragraph in paragraphs:
        if not paragraph:
            continue

        if is_note_header(paragraph):
            skipping_note = True
            continue

        if skipping_note:
            # The lines with act numbers and dates belong to the note.
            if is_act_line(paragraph):
                continue
            # The first real law line ends the note block.
            skipping_note = False

        cleaned.append(paragraph)

    return "\n".join(cleaned).strip()


def is_structure_heading(text: str) -> bool:
    """True for "I SKYRIUS", "II DALIS", "PENKTASIS SKIRSNIS", etc."""
    return bool(STRUCTURE_HEADING.match(text) or ORDINAL_SECTION.match(text))


# ---------------------------------------------------------------------------
# Finding the Code inside the file
# ---------------------------------------------------------------------------

def find_code_start(paragraphs: list[str]) -> int:
    """Find the line "LIETUVOS RESPUBLIKOS DARBO KODEKSAS".

    The file first contains the short approval law, whose title is
    "DARBO KODEKSO PATVIRTINIMO ... ĮSTATYMAS".  Looking for the exact title
    "DARBO KODEKSAS" skips that approval law.
    """
    for index, paragraph in enumerate(paragraphs):
        if paragraph == "DARBO KODEKSAS" or paragraph.endswith(" DARBO KODEKSAS"):
            return index + 1
    raise ValueError("Could not find the title 'DARBO KODEKSAS' in this file.")


def find_code_end(paragraphs: list[str], start: int) -> int:
    """Stop before the annex ("Priedas") and the list of amendments."""
    end = len(paragraphs)

    # The annex is called "priedas" and comes after the last article.
    for index in range(len(paragraphs) - 1, start - 1, -1):
        paragraph = paragraphs[index]

        if paragraph.lower() == "priedas":
            end = index
            # The heading may be split over three paragraphs:
            # "Lietuvos Respublikos" / "darbo kodekso" / "priedas".
            while end - 1 >= start and paragraphs[end - 1].lower() in {
                "lietuvos respublikos",
                "darbo kodekso",
                "lietuvos respublikos darbo kodekso",
            }:
                end -= 1
            break

        if ANNEX_HEADING.search(paragraph):
            # The heading is inside the last article's paragraph.  Keep the
            # paragraph for now; trim_annex_heading() will cut the heading off.
            end = index + 1
            break

    # "Pakeitimai:" starts the long list of amending laws.
    for index in range(start, end):
        if paragraphs[index] == "Pakeitimai:":
            end = index
            break

    return end


def trim_annex_heading(paragraphs: list[str]) -> None:
    """Remove an annex heading that got stuck to the last article's text."""
    if not paragraphs:
        return
    match = ANNEX_HEADING.search(paragraphs[-1])
    if match:
        paragraphs[-1] = paragraphs[-1][: match.start()].strip()


def _read_version(paragraphs: list[str], path: Path) -> tuple[str, str]:
    """Read "Suvestinė redakcija nuo ... iki ..." from the top of the file."""
    for paragraph in paragraphs:
        match = VERSION_LINE.search(paragraph)
        if match:
            return match.group(1), match.group(2) or ""

    # Fallback: the date in the file name (e.g. AR_2026-11-01.pdf).
    dates = re.findall(r"\d{4}-\d{2}-\d{2}", path.name)
    if dates:
        return dates[0], dates[1] if len(dates) > 1 else ""

    raise ValueError(
        f"Could not find the version date in {path.name}. "
        "Expected a line like 'Suvestinė redakcija nuo 2026-11-01 iki 2026-12-31'."
    )


# ---------------------------------------------------------------------------
# Splitting into articles
# ---------------------------------------------------------------------------

def _split_articles(
    paragraphs: list[str],
    source_file: str,
    valid_from: str,
    valid_to: str,
) -> list[Article]:
    """Split the Code body at every "N straipsnis." heading."""
    articles: list[Article] = []
    number = None
    title = ""
    body: list[str] = []

    def finish_article() -> None:
        if number is None:
            return
        text = clean_body(body)
        if text:
            articles.append(
                Article(
                    number=number,
                    title=title,
                    text=text,
                    source_file=source_file,
                    valid_from=valid_from,
                    valid_to=valid_to,
                )
            )

    for paragraph in paragraphs:
        heading = ARTICLE_HEADING.match(paragraph)

        if heading:
            finish_article()
            number = normalise_article_number(heading.group(1))
            title = heading.group(2).strip()
            body = []
        elif is_structure_heading(paragraph):
            # A new part/chapter/section starts: the previous article is over,
            # and the heading itself is not part of any article.
            finish_article()
            number = None
            title = ""
            body = []
        elif number is not None:
            body.append(paragraph)

    finish_article()
    return articles


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def read_law(path: str | Path) -> LawDocument:
    """Read one .docx or .pdf law file and return its articles."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".docx":
        paragraphs = _read_docx_paragraphs(path)
    elif suffix == ".pdf":
        paragraphs = _read_pdf_paragraphs(path)
    else:
        raise ValueError(f"Unsupported file type: {path.name} (use .docx or .pdf)")

    valid_from, valid_to = _read_version(paragraphs, path)

    start = find_code_start(paragraphs)
    end = find_code_end(paragraphs, start)
    paragraphs = paragraphs[:end]
    trim_annex_heading(paragraphs)

    articles = _split_articles(
        paragraphs[start:],
        source_file=path.name,
        valid_from=valid_from,
        valid_to=valid_to,
    )

    if not articles:
        raise ValueError(f"No articles found in {path.name}.")

    return LawDocument(
        path=path,
        valid_from=valid_from,
        valid_to=valid_to,
        articles=articles,
    )


def discover_law_files(documents_dir: str | Path) -> list[Path]:
    """Find all .docx and .pdf files in the documents folder."""
    documents_dir = Path(documents_dir)
    if not documents_dir.exists():
        raise FileNotFoundError(f"Documents folder does not exist: {documents_dir}")

    files = [
        path
        for path in sorted(documents_dir.iterdir())
        if path.suffix.lower() in {".docx", ".pdf"}
        and not path.name.startswith("~$")   # temporary Word files
    ]

    if not files:
        raise FileNotFoundError(f"No .docx or .pdf files found in {documents_dir}")

    return files


def read_all_laws(documents_dir: str | Path) -> list[LawDocument]:
    """Read every law file in the documents folder."""
    return [read_law(path) for path in discover_law_files(documents_dir)]


def newest_document(documents: list[LawDocument]) -> LawDocument:
    """Return the version with the latest "valid from" date."""
    return max(documents, key=lambda document: document.valid_from)


def select_document(
    documents: list[LawDocument],
    valid_from: str | None = None,
) -> LawDocument:
    """Pick one version by date, or the newest one if no date is given."""
    if valid_from is None:
        return newest_document(documents)

    for document in documents:
        if document.valid_from == valid_from:
            return document

    available = ", ".join(sorted(d.valid_from for d in documents))
    raise ValueError(
        f"No version valid from {valid_from}. Available versions: {available}"
    )
