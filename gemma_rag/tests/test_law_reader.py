"""Tests for reading and splitting the law.

These tests do not need Ollama.  Run them from the project folder with:

    python -m pytest -q
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from chunks import make_chunks
from law import (
    discover_law_files,
    newest_document,
    read_all_laws,
    select_document,
)

DOCUMENTS_DIR = Path(__file__).resolve().parents[1] / "documents"


@pytest.fixture(scope="module")
def laws():
    return read_all_laws(DOCUMENTS_DIR)


@pytest.fixture(scope="module")
def pdf_law(laws):
    return next(law for law in laws if law.path.suffix.lower() == ".pdf")


@pytest.fixture(scope="module")
def docx_law(laws):
    return next(law for law in laws if law.path.suffix.lower() == ".docx")


def article(law, number):
    return next(item for item in law.articles if item.number == number)


def test_both_files_are_found():
    suffixes = {path.suffix.lower() for path in discover_law_files(DOCUMENTS_DIR)}
    assert suffixes == {".pdf", ".docx"}


def test_versions_are_read_from_the_file_header(laws):
    versions = {law.valid_from for law in laws}
    assert versions == {"2026-06-07", "2026-11-01"}


def test_newest_version_is_selected(laws):
    assert newest_document(laws).valid_from == "2026-11-01"
    assert select_document(laws, "2026-06-07").valid_from == "2026-06-07"
    assert select_document(laws).valid_from == "2026-11-01"


def test_article_counts_and_missing_repealed_articles(pdf_law, docx_law):
    for law in (pdf_law, docx_law):
        assert len(law.articles) == 257
        numbers = {item.number for item in law.articles}
        assert "72¹" in numbers
        assert "721" not in numbers
        # 85-88 are repealed as a whole section, so they have no heading.
        assert not {"85", "86", "87", "88"} & numbers
        assert all(item.title for item in law.articles)


def test_approval_law_is_not_mixed_in(pdf_law, docx_law):
    for law in (pdf_law, docx_law):
        first = article(law, "1")
        assert first.title.startswith("Lietuvos Respublikos darbo kodekso paskirtis")
        assert "patvirtinimas" not in first.title.lower()


def test_inserted_article_72_1(pdf_law, docx_law):
    for law in (pdf_law, docx_law):
        inserted = article(law, "72¹")
        assert inserted.title.startswith("Kriterijai")
        assert "72¹ straipsn" in article(law, "72").text


def test_probation_article_has_the_new_rule(pdf_law):
    probation = article(pdf_law, "36")
    assert probation.title == "Susitarimas dėl išbandymo"
    assert "trys mėnesiai" in probation.text
    assert "šešių mėnesių" in probation.text
    assert "du Valstybės duomenų" in probation.text


def test_annual_leave_article(pdf_law, docx_law):
    for law in (pdf_law, docx_law):
        leave = article(law, "126")
        assert leave.title == "Kasmetinių atostogų sąvoka ir trukmė"
        assert "dvidešimt" in leave.text


def test_amendment_notes_are_removed(pdf_law, docx_law):
    markers = [
        "Straipsnio dalies pakeitimai",
        "Straipsnio pakeitimai",
        "TAR pastaba",
        "paskelbta TAR",
        "i. k. 20",
    ]
    for law in (pdf_law, docx_law):
        for item in law.articles:
            for marker in markers:
                assert marker not in item.text, (
                    f"{marker!r} left in article {item.number} of {law.path.name}"
                )


def test_pdf_page_numbers_are_removed(pdf_law):
    probation = article(pdf_law, "36")
    # This sentence is split by page number 21 in the PDF.
    assert "terminas turi būti proporcingas" in probation.text
    assert not re.search(r"(?<!\d)21(?!\d)", probation.text)


def test_chunks_keep_article_information(docx_law):
    chunks = make_chunks(docx_law)

    for chunk in chunks:
        assert chunk.text.startswith(f"{chunk.article_number} straipsnis.")
        assert chunk.title == article(docx_law, chunk.article_number).title
        assert chunk.valid_from == docx_law.valid_from
        assert chunk.source_file == docx_law.path.name

    # A long article is split, but every piece keeps the article number.
    long_article_chunks = [
        chunk for chunk in chunks if chunk.article_number == "171"
    ]
    assert len(long_article_chunks) > 1
    assert all(
        chunk.text.startswith("171 straipsnis.") for chunk in long_article_chunks
    )
