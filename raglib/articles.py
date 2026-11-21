from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from raglib.ingest import (
    ARTICLE_HEADING,
    ENGLISH_ARTICLE_HEADING,
    find_law_files,
    is_act_line,
    is_note_header,
    is_structure_heading,
    read_paragraphs,
)

# "Suvestinė redakcija nuo 2026-11-01 iki 2026-12-31" at the top of every file.
VERSION_LINE = re.compile(
    r"Suvestinė redakcija nuo (\d{4}-\d{2}-\d{2})"
    r"(?:\s+iki\s+(\d{4}-\d{2}-\d{2}))?"
)

# The Code ends with an annex: "Lietuvos Respublikos darbo kodekso priedas".
ANNEX_HEADING = re.compile(
    r"Lietuvos Respublikos\s+darbo kodekso\s+priedas", re.IGNORECASE
)

# The annex heading can be split over several paragraphs.
ANNEX_HEADING_PARTS = {
    "lietuvos respublikos",
    "darbo kodekso",
    "lietuvos respublikos darbo kodekso",
}


@dataclass
class Article:
    number: str
    title: str
    text: str
    source_file: str
    valid_from: str
    valid_to: str


@dataclass
class LawVersion:
    path: Path
    valid_from: str
    valid_to: str
    articles: list[Article]


def read_version_dates(paragraphs: list[str], path: Path) -> tuple[str, str]:
    for paragraph in paragraphs:
        match = VERSION_LINE.search(paragraph)
        if match:
            return match.group(1), match.group(2) or ""

    dates_in_file_name = re.findall(r"\d{4}-\d{2}-\d{2}", path.name)
    if dates_in_file_name:
        valid_to = dates_in_file_name[1] if len(dates_in_file_name) > 1 else ""
        return dates_in_file_name[0], valid_to

    raise ValueError(
        f"No version date in {path.name}. "
        "The file should have a line like 'Suvestinė redakcija nuo 2026-11-01 iki 2026-12-31'."
    )


def find_code_start(paragraphs: list[str]) -> int:
    """Index of the first paragraph after the title "DARBO KODEKSAS"."""
    # The file starts with the short approval law ("DARBO KODEKSO PATVIRTINIMO ...");
    # looking for the exact title skips it.
    for index, paragraph in enumerate(paragraphs):
        if paragraph == "DARBO KODEKSAS" or paragraph.endswith(" DARBO KODEKSAS"):
            return index + 1
    raise ValueError("This file does not contain the title 'DARBO KODEKSAS'.")


def find_annex_end(paragraphs: list[str], start: int) -> int:
    """Index where the annex starts, or the file length when there is no annex."""
    for index in range(len(paragraphs) - 1, start - 1, -1):
        paragraph = paragraphs[index]

        if paragraph.lower() == "priedas":
            end = index
            while end - 1 >= start and paragraphs[end - 1].lower() in ANNEX_HEADING_PARTS:
                end -= 1
            return end

        if ANNEX_HEADING.search(paragraph):
            # The heading is stuck to the last article; trim_annex_heading cuts it off.
            return index + 1

    return len(paragraphs)


def find_code_end(paragraphs: list[str], start: int) -> int:
    """Index where the Code stops: before the annex and the list of amendments."""
    end = find_annex_end(paragraphs, start)

    for index in range(start, end):
        if paragraphs[index] == "Pakeitimai:":
            return index
    return end


def trim_annex_heading(paragraphs: list[str]) -> list[str]:
    """Cut an annex heading off the end of the last paragraph."""
    if not paragraphs:
        return paragraphs
    match = ANNEX_HEADING.search(paragraphs[-1])
    if not match:
        return paragraphs
    return paragraphs[:-1] + [paragraphs[-1][: match.start()].strip()]


def remove_amendment_notes(paragraphs: list[str]) -> str:
    """Join one article's paragraphs, one per line, without amendment notes."""
    kept = []
    skipping_note = False

    for paragraph in paragraphs:
        if not paragraph:
            continue

        if is_note_header(paragraph):
            skipping_note = True
            continue

        if skipping_note:
            if is_act_line(paragraph):
                continue
            skipping_note = False

        kept.append(paragraph)

    return "\n".join(kept).strip()


def normalise_article_number(number: str) -> str:
    """"72 - 1" becomes "72¹"."""
    number = re.sub(r"\s+", "", number)
    return re.sub(r"-1$", "¹", number)


ENGLISH_VERSION = re.compile(
    r"Consolidated version as of (\d{1,2}) ([A-Za-z]+) (\d{4})",
    re.IGNORECASE,
)
MONTH_NUMBERS = {
    "january": "01", "february": "02", "march": "03", "april": "04",
    "may": "05", "june": "06", "july": "07", "august": "08",
    "september": "09", "october": "10", "november": "11", "december": "12",
}


def read_english_version_dates(paragraphs: list[str]) -> tuple[str, str]:
    for paragraph in paragraphs:
        match = ENGLISH_VERSION.search(paragraph)
        if match:
            day = match.group(1).zfill(2)
            month = MONTH_NUMBERS.get(match.group(2).lower())
            if month:
                return f"{match.group(3)}-{month}-{day}", ""
    raise ValueError("The English document has no 'Consolidated version as of ...' date.")


def group_english_paragraphs_by_article(
    paragraphs: list[str],
) -> list[tuple[str, str, list[str]]]:
    groups = []
    current = None
    for paragraph in paragraphs:
        heading = ENGLISH_ARTICLE_HEADING.match(paragraph)
        if heading:
            current = (heading.group(1), heading.group(2).strip(), [])
            groups.append(current)
        elif current is not None:
            if paragraph.startswith("Amendments to the Article"):
                continue
            if paragraph.lower().startswith("no. ") and "published in" in paragraph.lower():
                continue
            current[2].append(paragraph)
    return groups


def group_paragraphs_by_article(
    paragraphs: list[str],
) -> list[tuple[str, str, list[str]]]:
    """List of (number, title, body paragraphs), one entry per article heading."""
    groups = []
    current = None

    for paragraph in paragraphs:
        heading = ARTICLE_HEADING.match(paragraph)

        if heading:
            number = normalise_article_number(heading.group(1))
            current = (number, heading.group(2).strip(), [])
            groups.append(current)
        elif is_structure_heading(paragraph):
            # A new part, chapter or section ends the article and is not part of it.
            current = None
        elif current is not None:
            current[2].append(paragraph)

    return groups


def split_into_articles(
    paragraphs: list[str],
    source_file: str,
    valid_from: str,
    valid_to: str,
) -> list[Article]:
    articles = []

    for number, title, body in group_paragraphs_by_article(paragraphs):
        text = remove_amendment_notes(body)
        if not text:
            continue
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

    return articles


def read_law(path: Path) -> LawVersion:
    return read_law_in_language(path, "lt")


def read_law_in_language(path: Path, document_language: str = "lt") -> LawVersion:
    paragraphs = read_paragraphs(path)
    if document_language == "en":
        valid_from, valid_to = read_english_version_dates(paragraphs)
        start = next(
            (
                index
                for index, paragraph in enumerate(paragraphs)
                if ENGLISH_ARTICLE_HEADING.match(paragraph)
            ),
            None,
        )
        if start is None:
            raise ValueError(f"No English article headings were found in {path.name}.")
        start_paragraph = paragraphs[start]
        if start_paragraph.startswith("Article 1.") and "Approval" in start_paragraph:
            first_code_article = next(
                (
                    index
                    for index, paragraph in enumerate(paragraphs[start + 1:], start + 1)
                    if ENGLISH_ARTICLE_HEADING.match(paragraph)
                    and "Purpose of the Labour Code" in paragraph
                ),
                None,
            )
            if first_code_article is not None:
                start = first_code_article
        code_paragraphs = paragraphs[start:]
        groups = group_english_paragraphs_by_article(code_paragraphs)
        articles = []
        for number, title, body in groups:
            text = "\n".join(body).strip()
            if not text:
                continue
            articles.append(
                Article(
                    number=number,
                    title=title,
                    text=text,
                    source_file=path.name,
                    valid_from=valid_from,
                    valid_to=valid_to,
                )
            )
        if not articles:
            raise ValueError(f"No English articles were found in {path.name}.")
        return LawVersion(
            path=path, valid_from=valid_from, valid_to=valid_to, articles=articles
        )

    valid_from, valid_to = read_version_dates(paragraphs, path)

    start = find_code_start(paragraphs)
    end = find_code_end(paragraphs, start)
    code_paragraphs = trim_annex_heading(paragraphs[:end])[start:]

    articles = split_into_articles(code_paragraphs, path.name, valid_from, valid_to)
    if not articles:
        raise ValueError(f"No articles were found in {path.name}.")

    return LawVersion(
        path=path, valid_from=valid_from, valid_to=valid_to, articles=articles
    )


def read_all_laws(docs_dir: Path, document_language: str = "lt") -> list[LawVersion]:
    laws = []
    file_by_valid_from = {}

    for path in find_law_files(docs_dir, document_language):
        law = read_law_in_language(path, document_language)
        if law.valid_from in file_by_valid_from:
            other_name = file_by_valid_from[law.valid_from]
            raise ValueError(
                f"Both {other_name} and {path.name} start on {law.valid_from}."
            )
        file_by_valid_from[law.valid_from] = path.name
        laws.append(law)

    return laws


def newest_version(laws: list[LawVersion]) -> LawVersion:
    return max(laws, key=lambda law: law.valid_from)
