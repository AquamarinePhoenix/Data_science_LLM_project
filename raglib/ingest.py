from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import docx
import pymupdf

# An inserted article is written with a superscript: 72 + 1 = 72¹.
SUPERSCRIPT_DIGITS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")

# "36 straipsnis. Susitarimas dėl išbandymo". The number can also be "72¹" (docx)
# or "72 - 1" / "721" (pdf).
ARTICLE_HEADING = re.compile(
    r"^(\d{1,3}(?:[¹²³⁴⁵⁶⁷⁸⁹]|-\s*\d+)?)\s+straipsnis\s*\.\s*(.*)$"
)
ENGLISH_ARTICLE_HEADING = re.compile(
    r"^Article\s+(\d{1,3}(?:\([^)]+\))?)\.\s*(.*)$",
    re.IGNORECASE,
)

# These lines begin the amendment history and are not part of the law.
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
    "TAR pastaba:",
    "TAR pastaba.",
)

# A line inside an amendment block, for example "Nr. XIV-1189, 2022-06-28, paskelbta TAR ...".
ACT_LINE = re.compile(
    r"^(Nr\.|Nr\s*,|\d{4}-\d{2}-\d{2}\b|paskelbta TAR|i\. k\.|į\. k\.)"
)

# Part, chapter and section headings are structure, not article text. A cross-reference
# such as "3 dalis);" is ordinary law text, so an Arabic number counts only for a
# repealed section ("4 skirsnis.").
STRUCTURE_HEADING = re.compile(
    r"^(?:[IVXLCDM]+\s+(?:dalis|skyrius|skirsnis)|\d+\s+skirsnis)\b",
    re.IGNORECASE,
)

# The PDF puts a section heading and its title on one line:
# "ANTRASIS SKIRSNIS PAPILDOMOS DARBO SUTARTIES SĄLYGOS".
ORDINAL_SECTION = re.compile(
    r"^[A-ZĄČĘĖĮŠŲŪŽ]+(?:\s+[A-ZĄČĘĖĮŠŲŪŽ]+)*\s+(?:SKIRSNIS|SKYRIUS|DALIS)\b"
)

LEGAL_PARAGRAPH_START = re.compile(r"^\d+[\.\)]\s")
BARE_NUMBER = re.compile(r"\d{1,3}")
SPLIT_HEADING_NEXT_LINE = re.compile(r"^straipsnis\s*\.")

BOLD_FLAG = 16
SUPERSCRIPT_FLAG = 1
LAW_SUFFIXES = {".docx", ".pdf"}


# --- Finding the files ---

def find_law_files(docs_dir: Path, document_language: str = "lt") -> list[Path]:
    if not docs_dir.exists():
        raise FileNotFoundError(f"The documents folder is missing: {docs_dir}")

    files = []
    for path in sorted(docs_dir.iterdir()):
        if path.name.startswith("~$"):
            continue
        if path.suffix.lower() not in LAW_SUFFIXES:
            continue
        if document_language == "lt":
            if (
                "Lithuanian_Labour_Code_EN" not in path.name
                and "261101" not in path.name
            ):
                files.append(path)
        elif document_language == "en":
            if "Lithuanian_Labour_Code_EN" in path.name:
                files.append(path)
        else:
            raise ValueError("document_language must be 'lt' or 'en'.")

    if document_language == "en":
        docx_files = [path for path in files if path.suffix.lower() == ".docx"]
        if docx_files:
            files = docx_files
        if len(files) > 1:
            files = [files[0]]

    if not files:
        raise FileNotFoundError(f"There are no .docx or .pdf files in {docs_dir}")
    return files


# --- Cleaning lines ---

def normalise_line(text: str) -> str:
    """One clean line: NFC letters, normal spaces and no newlines."""
    # Word and PDF can store the same letter in different Unicode forms; NFC makes them equal.
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    return text.strip()


def is_note_header(text: str) -> bool:
    return text.startswith(NOTE_STARTS)


def is_act_line(text: str) -> bool:
    return bool(ACT_LINE.match(text))


def is_structure_heading(text: str) -> bool:
    return bool(STRUCTURE_HEADING.match(text) or ORDINAL_SECTION.match(text))


# --- Word files ---

def run_is_superscript(run) -> bool:
    if run.font.superscript:
        return True
    # The formatting can also be stored directly in the XML.
    properties = run._element.rPr
    if properties is None or properties.vertAlign is None:
        return False
    return properties.vertAlign.val == "superscript"


def read_docx_paragraphs(path: Path) -> list[str]:
    document = docx.Document(str(path))
    paragraphs = []

    for paragraph in document.paragraphs:
        pieces = []
        for run in paragraph.runs:
            text = run.text
            # Word stores a superscript as formatting, not as text. Without this,
            # article 72¹ would be read as article 721.
            if run_is_superscript(run):
                text = text.translate(SUPERSCRIPT_DIGITS)
            pieces.append(text)
        paragraphs.append(normalise_line("".join(pieces)))

    return paragraphs


# --- PDF files ---

def line_is_bold(line: dict) -> bool:
    spans = [span for span in line["spans"] if span["text"].strip()]
    if not spans:
        return False
    for span in spans:
        span_is_bold = span["flags"] & BOLD_FLAG or "Bold" in span["font"]
        if not span_is_bold:
            return False
    return True


def span_text(span: dict) -> str:
    text = span["text"]
    if span["flags"] & SUPERSCRIPT_FLAG:
        text = text.translate(SUPERSCRIPT_DIGITS)
    return text


def read_pdf_lines(path: Path) -> list[tuple[str, bool]]:
    """Every PDF line as (text, is_bold). A page break is an empty line."""
    document = pymupdf.open(str(path))
    lines = []

    for page in document:
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                text = normalise_line("".join(span_text(span) for span in line["spans"]))
                lines.append((text, line_is_bold(line)))
        lines.append(("", False))

    return lines


def is_end_of_split_heading_title(word: str) -> bool:
    return (
        not word
        or bool(LEGAL_PARAGRAPH_START.match(word))
        or is_note_header(word)
        or is_act_line(word)
        or bool(ARTICLE_HEADING.match(word))
    )


def merge_split_headings(lines: list[tuple[str, bool]]) -> list[tuple[str, bool]]:
    """Join article headings that the PDF split into one word per line.

    "84" / "straipsnis." / "Pameistrystės" / "darbo" ... becomes one bold line.
    Without this, the bare "84" would look like a page number.
    """
    merged = []
    index = 0

    while index < len(lines):
        text, bold = lines[index]
        next_text = lines[index + 1][0] if index + 1 < len(lines) else ""

        starts_split_heading = bool(
            BARE_NUMBER.fullmatch(text) and SPLIT_HEADING_NEXT_LINE.match(next_text)
        )
        if not starts_split_heading:
            merged.append((text, bold))
            index += 1
            continue

        words = [text, next_text]
        index += 2
        while index < len(lines) and not is_end_of_split_heading_title(lines[index][0]):
            words.append(lines[index][0])
            index += 1
        merged.append((normalise_line(" ".join(words)), True))

    return merged


def is_short_note_header(text: str) -> bool:
    """A note header whose next line is already law text ("TAR pastaba" runs on)."""
    return is_note_header(text) and not text.startswith(("TAR pastaba:", "TAR pastaba."))


def starts_new_paragraph(
    text: str,
    bold: bool,
    current: list[str],
    current_bold: bool | None,
    previous_line: str,
) -> bool:
    if not current:
        return False
    if bold != current_bold:
        return True
    if ARTICLE_HEADING.match(text) or is_note_header(text) or is_act_line(text):
        return True
    if is_structure_heading(text) or LEGAL_PARAGRAPH_START.match(text):
        return True
    if is_act_line(previous_line) or is_short_note_header(previous_line):
        return True
    if ARTICLE_HEADING.match(current[0]) and not bold:
        # A heading that is not bold continues only on lowercase lines.
        return not text[:1].islower()
    return False


def join_lines_into_paragraphs(lines: list[tuple[str, bool]]) -> list[str]:
    paragraphs = []
    current: list[str] = []
    current_bold = None
    previous_line = ""

    for text, bold in lines:
        if not text or BARE_NUMBER.fullmatch(text):
            if current:
                paragraphs.append(normalise_line(" ".join(current)))
            current = []
            current_bold = None
            previous_line = ""
            continue

        if starts_new_paragraph(text, bold, current, current_bold, previous_line):
            paragraphs.append(normalise_line(" ".join(current)))
            current = []
            current_bold = None

        current.append(text)
        if current_bold is None:
            current_bold = bold
        previous_line = text

    if current:
        paragraphs.append(normalise_line(" ".join(current)))
    return paragraphs


def read_pdf_paragraphs(path: Path) -> list[str]:
    lines = read_pdf_lines(path)
    lines = merge_split_headings(lines)
    return join_lines_into_paragraphs(lines)


# --- Entry points ---

def read_paragraphs(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return read_docx_paragraphs(path)
    if suffix == ".pdf":
        return read_pdf_paragraphs(path)
    raise ValueError(f"Cannot read {path.name}: use a .docx or .pdf file")
