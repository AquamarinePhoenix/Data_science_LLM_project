import unicodedata
from pathlib import Path

import pytest

from raglib.ingest import (
    find_law_files,
    normalise_line,
    read_docx_paragraphs,
    read_paragraphs,
    read_pdf_paragraphs,
)

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
PDF_PATH = DOCS_DIR / "AR_2026-11-01.pdf"
DOCX_PATH = DOCS_DIR / "darbo_kodeksas_etar_2026-06-07_iki_2026-10-31.docx"


@pytest.fixture(scope="module")
def pdf_paragraphs():
    return read_pdf_paragraphs(PDF_PATH)


@pytest.fixture(scope="module")
def docx_paragraphs():
    return read_docx_paragraphs(DOCX_PATH)


# find_law_files

def test_both_law_files_in_docs_are_found():
    found = find_law_files(DOCS_DIR)
    assert PDF_PATH in found
    assert DOCX_PATH in found


def test_files_in_reference_folder_are_not_found():
    found = find_law_files(DOCS_DIR)
    assert all("reference" not in path.parts[-2:-1] for path in found)
    assert len(found) == 2


def test_found_files_are_sorted():
    found = find_law_files(DOCS_DIR)
    assert found == sorted(found)


def test_english_mode_reads_only_the_english_word_file():
    assert find_law_files(DOCS_DIR, "en") == [DOCS_DIR / "Lithuanian_Labour_Code_EN.docx"]


def test_other_file_types_are_not_found(tmp_path):
    (tmp_path / "law.docx").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("x")
    (tmp_path / "page.html").write_text("x")
    assert find_law_files(tmp_path) == [tmp_path / "law.docx"]


def test_word_temp_files_are_skipped(tmp_path):
    (tmp_path / "law.docx").write_bytes(b"x")
    (tmp_path / "~$law.docx").write_bytes(b"x")
    assert find_law_files(tmp_path) == [tmp_path / "law.docx"]


def test_missing_folder_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_law_files(tmp_path / "does_not_exist")


def test_empty_folder_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_law_files(tmp_path)


def test_folder_with_only_temp_files_raises_file_not_found(tmp_path):
    (tmp_path / "~$law.docx").write_bytes(b"x")
    with pytest.raises(FileNotFoundError):
        find_law_files(tmp_path)


# normalise_line

def test_decomposed_i_with_ogonek_becomes_one_letter():
    decomposed = "į"
    assert normalise_line(decomposed) == "į"
    assert normalise_line("į") == "į"


def test_non_breaking_spaces_become_normal_spaces():
    assert normalise_line("a b") == "a b"


def test_newlines_become_spaces():
    assert normalise_line("a\nb\n  c") == "a b c"


def test_repeated_spaces_become_one_space():
    assert normalise_line("a   b \t c") == "a b c"


def test_outer_whitespace_is_removed():
    assert normalise_line("  a b \n") == "a b"


# read_docx_paragraphs

def test_docx_paragraphs_are_not_empty(docx_paragraphs):
    assert len(docx_paragraphs) > 1000


def test_docx_keeps_article_72_with_superscript_one(docx_paragraphs):
    assert any(p.startswith("72¹ straipsnis.") for p in docx_paragraphs)


def test_docx_never_turns_72_superscript_one_into_721(docx_paragraphs):
    assert not any(p.startswith("721 straipsnis.") for p in docx_paragraphs)


def test_docx_paragraphs_are_nfc_without_odd_spaces(docx_paragraphs):
    for paragraph in docx_paragraphs:
        assert paragraph == unicodedata.normalize("NFC", paragraph)
        assert " " not in paragraph
        assert "\n" not in paragraph


# read_pdf_paragraphs

def test_pdf_paragraphs_are_not_empty(pdf_paragraphs):
    assert len(pdf_paragraphs) > 1000


def test_pdf_keeps_article_72_with_superscript_one(pdf_paragraphs):
    assert any(p.startswith("72¹ straipsnis.") for p in pdf_paragraphs)


def test_pdf_never_turns_72_superscript_one_into_721(pdf_paragraphs):
    assert not any(p.startswith("721 straipsnis.") for p in pdf_paragraphs)


def test_pdf_sentence_split_by_page_number_is_whole(pdf_paragraphs):
    assert any("terminas turi būti proporcingas" in p for p in pdf_paragraphs)


def test_pdf_has_no_paragraph_that_is_only_a_page_number(pdf_paragraphs):
    page_numbers = [p for p in pdf_paragraphs if p.isdigit() and int(p) <= 200]
    assert page_numbers == []


def test_pdf_paragraphs_are_nfc_without_odd_spaces(pdf_paragraphs):
    for paragraph in pdf_paragraphs:
        assert paragraph == unicodedata.normalize("NFC", paragraph)
        assert " " not in paragraph
        assert "\n" not in paragraph


def test_pdf_article_heading_split_one_word_per_line_is_joined(pdf_paragraphs):
    assert any(p.startswith("84 straipsnis.") for p in pdf_paragraphs)


# read_paragraphs

def test_read_paragraphs_reads_docx_like_the_docx_reader(docx_paragraphs):
    assert read_paragraphs(DOCX_PATH) == docx_paragraphs


def test_read_paragraphs_reads_pdf_like_the_pdf_reader(pdf_paragraphs):
    assert read_paragraphs(PDF_PATH) == pdf_paragraphs


def test_read_paragraphs_rejects_unsupported_suffix(tmp_path):
    text_file = tmp_path / "law.txt"
    text_file.write_text("x")
    with pytest.raises(ValueError):
        read_paragraphs(text_file)
