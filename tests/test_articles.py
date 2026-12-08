from __future__ import annotations

import difflib
import re
import shutil
import unicodedata
from pathlib import Path

import pytest

from raglib import config
from raglib.articles import (
    find_code_start,
    is_structure_heading,
    newest_version,
    read_all_laws,
    read_law_in_language,
    read_version_dates,
    remove_amendment_notes,
)

# Articles changed by the amending law Nr. XV-1058 (valid from 2026-11-01).
CHANGED_BY_XV_1058 = {
    "33", "36", "40", "41", "49", "52", "58", "59", "60", "112", "113",
    "118", "119", "127", "133", "140", "146", "147", "156", "166", "175",
    "181", "192", "193", "194", "197", "210", "211", "217", "236", "237",
    "244", "245", "247", "250", "251", "252", "253",
}

# These PDF articles used to end with the next section's heading.
ARTICLES_WITH_STUCK_HEADINGS = [
    "34", "66", "71", "80", "92", "95", "99", "106", "109", "121", "168",
    "176", "178", "179", "185", "202", "209",
]


@pytest.fixture(scope="module")
def laws():
    return read_all_laws(config.DOCS_DIR)


@pytest.fixture(scope="module")
def pdf_law(laws):
    return next(law for law in laws if law.path.suffix.lower() == ".pdf")


@pytest.fixture(scope="module")
def docx_law(laws):
    return next(law for law in laws if law.path.suffix.lower() == ".docx")


def find_article(law, number):
    return next(item for item in law.articles if item.number == number)


def squash(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def word_similarity(first, second):
    return difflib.SequenceMatcher(
        None,
        re.findall(r"\w+", first.lower()),
        re.findall(r"\w+", second.lower()),
        autojunk=False,
    ).ratio()


def test_versions_are_read_from_the_file_header(laws):
    assert {law.valid_from for law in laws} == {"2026-06-07", "2026-11-01"}


def test_newest_version_is_2026_11_01(laws):
    assert newest_version(laws).valid_from == "2026-11-01"


def test_each_file_has_257_articles(pdf_law, docx_law):
    assert len(pdf_law.articles) == 257
    assert len(docx_law.articles) == 257


def test_article_72_with_superscript_one_is_present(pdf_law, docx_law):
    for law in (pdf_law, docx_law):
        numbers = {item.number for item in law.articles}
        assert "72¹" in numbers
        assert "721" not in numbers


def test_repealed_articles_85_to_88_are_absent(pdf_law, docx_law):
    for law in (pdf_law, docx_law):
        numbers = {item.number for item in law.articles}
        assert not {"85", "86", "87", "88"} & numbers


def test_every_article_has_a_title(pdf_law, docx_law):
    for law in (pdf_law, docx_law):
        assert all(item.title for item in law.articles)


def test_approval_law_is_not_mixed_in(pdf_law, docx_law):
    for law in (pdf_law, docx_law):
        first = find_article(law, "1")
        assert first.title.startswith("Lietuvos Respublikos darbo kodekso paskirtis")
        assert "patvirtinimas" not in first.title.lower()


def test_inserted_article_72_1_is_found_and_referenced(pdf_law, docx_law):
    for law in (pdf_law, docx_law):
        assert find_article(law, "72¹").title.startswith("Kriterijai")
        assert "72¹ straipsn" in find_article(law, "72").text


def test_probation_article_has_the_new_rule(pdf_law):
    probation = find_article(pdf_law, "36")
    assert probation.title == "Susitarimas dėl išbandymo"
    assert "trys mėnesiai" in probation.text
    assert "šešių mėnesių" in probation.text
    assert "du Valstybės duomenų" in probation.text


def test_annual_leave_article_126(pdf_law, docx_law):
    for law in (pdf_law, docx_law):
        leave = find_article(law, "126")
        assert leave.title == "Kasmetinių atostogų sąvoka ir trukmė"
        assert "dvidešimt" in leave.text


def test_amendment_notes_are_removed_from_articles(pdf_law, docx_law):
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
    probation = find_article(pdf_law, "36")
    # This sentence is split by page number 21 in the PDF.
    assert "terminas turi būti proporcingas" in probation.text
    assert not re.search(r"(?<!\d)21(?!\d)", probation.text)


def test_pdf_article_110_is_complete(pdf_law):
    text = find_article(pdf_law, "110").text
    assert "4) pareigos pranešti apie darbo pamainų grafikus" in text
    assert "5) kasmetinių atostogų suteikimo eilės" in text
    assert "6) mokymosi atostogų apmokėjimo" in text
    assert "7) darbuotojų teisės pasinaudoti" in text
    assert "(šio kodekso 127 straipsnis)" in text


def test_pdf_article_110_equals_word_with_1593_characters(pdf_law, docx_law):
    pdf_text = find_article(pdf_law, "110").text
    word_text = find_article(docx_law, "110").text
    assert squash(pdf_text) == squash(word_text)
    assert len(pdf_text) == len(word_text) == 1593


def test_articles_that_used_to_end_with_a_heading_do_not(pdf_law):
    for number in ARTICLES_WITH_STUCK_HEADINGS:
        last_line = find_article(pdf_law, number).text.splitlines()[-1]
        assert not is_structure_heading(last_line), (
            f"article {number} still ends with a heading: {last_line!r}"
        )


def test_no_article_contains_a_structure_heading(pdf_law, docx_law):
    for law in (pdf_law, docx_law):
        for item in law.articles:
            for line in item.text.splitlines():
                assert not is_structure_heading(line), (
                    f"article {item.number} contains heading {line!r}"
                )


def test_all_article_text_is_nfc(pdf_law, docx_law):
    for law in (pdf_law, docx_law):
        for item in law.articles:
            assert unicodedata.is_normalized("NFC", item.text)


def test_articles_carry_their_file_and_version(pdf_law, docx_law):
    for law in (pdf_law, docx_law):
        for item in law.articles:
            assert item.source_file == law.path.name
            assert item.valid_from == law.valid_from
            assert item.valid_to == law.valid_to


def test_219_unchanged_articles_are_almost_identical(pdf_law, docx_law):
    pdf_articles = {item.number: item.text for item in pdf_law.articles}
    word_articles = {item.number: item.text for item in docx_law.articles}

    compared = 0
    for number, pdf_text in pdf_articles.items():
        if number in CHANGED_BY_XV_1058 or number not in word_articles:
            continue
        compared += 1
        similarity = word_similarity(pdf_text, word_articles[number])
        assert similarity >= 0.98, (
            f"unchanged article {number} differs too much (similarity {similarity:.3f})"
        )
    assert compared == 219


def test_version_dates_are_read_from_the_version_line():
    paragraphs = [
        "Darbo kodeksas",
        "Suvestinė redakcija nuo 2026-11-01 iki 2026-12-31",
    ]
    assert read_version_dates(paragraphs, Path("whatever.docx")) == (
        "2026-11-01",
        "2026-12-31",
    )


def test_version_without_end_date_has_empty_valid_to():
    paragraphs = ["Suvestinė redakcija nuo 2026-11-01"]
    assert read_version_dates(paragraphs, Path("whatever.docx")) == ("2026-11-01", "")


def test_version_dates_fall_back_to_the_file_name():
    paragraphs = ["Darbo kodeksas", "no version line here"]
    path = Path("darbo_kodeksas_2026-06-07_iki_2026-10-31.docx")
    assert read_version_dates(paragraphs, path) == ("2026-06-07", "2026-10-31")


def test_amendment_note_with_act_lines_is_dropped_and_next_law_line_kept():
    paragraphs = [
        "Pirma darbo sutarties dalis.",
        "Straipsnio dalies pakeitimai:",
        "Nr. XIV-1189, 2022-06-28, paskelbta TAR 2022-07-05, i. k. 2022-15000",
        "2022-06-28",
        "Antra darbo sutarties dalis.",
    ]
    text = remove_amendment_notes(paragraphs)
    assert text == "Pirma darbo sutarties dalis.\nAntra darbo sutarties dalis."


def test_roman_numeral_part_is_a_structure_heading():
    assert is_structure_heading("I DALIS BENDROSIOS NUOSTATOS")


def test_ordinal_section_with_title_is_a_structure_heading():
    assert is_structure_heading("ANTRASIS SKIRSNIS PAPILDOMOS DARBO SUTARTIES SĄLYGOS")


def test_cross_reference_to_a_part_is_not_a_structure_heading():
    assert not is_structure_heading("3 dalis);")


def test_missing_code_title_raises_value_error():
    paragraphs = ["DARBO KODEKSO PATVIRTINIMO ĮSTATYMAS", "1 straipsnis. Kažkas"]
    with pytest.raises(ValueError):
        find_code_start(paragraphs)


def test_real_english_document_parses_articles():
    law = read_law_in_language(
        config.DOCS_DIR / "Lithuanian_Labour_Code_EN.docx",
        "en",
    )
    assert law.valid_from == "2027-01-01"
    assert law.valid_to == ""
    assert len(law.articles) == 256
    assert law.articles[0].number == "1"


def test_english_amendment_notes_are_removed_without_losing_article_text():
    law = read_law_in_language(
        config.DOCS_DIR / "Lithuanian_Labour_Code_EN.docx",
        "en",
    )
    markers = (
        "Amendments to the Article",
        "Amendments to the paragraph",
        "Amendments to the point",
        "Amendments to the clause",
    )
    for article in law.articles:
        assert not any(marker in article.text for marker in markers), article.number

    article_58 = find_article(law, "58")
    assert "absence from work for the whole working day or shift" in article_58.text
    assert "other breaches by which the employee's work duties are grossly breached" in article_58.text


def test_two_files_with_the_same_valid_from_date_raise_value_error(tmp_path):
    source = config.DOCS_DIR / "darbo_kodeksas_etar_2026-06-07_iki_2026-10-31.docx"
    first = tmp_path / "kodeksas_a.docx"
    second = tmp_path / "kodeksas_b.docx"
    shutil.copy(source, first)
    shutil.copy(source, second)

    with pytest.raises(ValueError) as error:
        read_all_laws(tmp_path)

    assert first.name in str(error.value)
    assert second.name in str(error.value)
