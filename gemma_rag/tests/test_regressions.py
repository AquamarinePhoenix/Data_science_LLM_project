"""Tests for the fixed data problems, language detection and quotes.

These tests do not need Ollama.  Run them from the project folder with:

    python -m pytest -q
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from pathlib import Path

import pytest

import config
from answer import detect_language, extract_quotes, verify_quote
from law import _normalise, is_structure_heading, read_all_laws
from search import active_settings, query_variants

DOCUMENTS_DIR = Path(__file__).resolve().parents[1] / "documents"

# Articles changed by the amending law Nr. XV-1058 (valid from 2026-11-01).
# All other articles should be the same in both files.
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
    return read_all_laws(DOCUMENTS_DIR)


@pytest.fixture(scope="module")
def pdf_law(laws):
    return next(law for law in laws if law.path.suffix.lower() == ".pdf")


@pytest.fixture(scope="module")
def docx_law(laws):
    return next(law for law in laws if law.path.suffix.lower() == ".docx")


def article(law, number):
    return next(item for item in law.articles if item.number == number)


def squash(text):
    """Ignore line breaks and extra spaces, as quote checking does."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def word_similarity(first, second):
    """Share of words that the two texts have in a common order."""
    return difflib.SequenceMatcher(
        None,
        re.findall(r"\w+", first.lower()),
        re.findall(r"\w+", second.lower()),
        autojunk=False,
    ).ratio()


def test_pdf_article_110_is_complete_and_matches_word(pdf_law, docx_law):
    pdf_text = article(pdf_law, "110").text
    word_text = article(docx_law, "110").text

    # The four points that the PDF used to lose.
    assert "4) pareigos pranešti apie darbo pamainų grafikus" in pdf_text
    assert "5) kasmetinių atostogų suteikimo eilės" in pdf_text
    assert "6) mokymosi atostogų apmokėjimo" in pdf_text
    assert "7) darbuotojų teisės pasinaudoti" in pdf_text
    assert "(šio kodekso 127 straipsnis)" in pdf_text

    assert squash(pdf_text) == squash(word_text)
    assert len(pdf_text) == len(word_text) == 1593


def test_pdf_articles_do_not_end_with_a_section_heading(pdf_law):
    for number in ARTICLES_WITH_STUCK_HEADINGS:
        text = article(pdf_law, number).text
        last_line = text.splitlines()[-1]
        assert not is_structure_heading(last_line), (
            f"article {number} still ends with a heading: {last_line!r}"
        )

    # No article should contain a heading line at all.
    for item in pdf_law.articles:
        for line in item.text.splitlines():
            assert not is_structure_heading(line), (
                f"article {item.number} contains heading {line!r}"
            )


def test_all_article_text_is_nfc(pdf_law, docx_law):
    for law in (pdf_law, docx_law):
        for item in law.articles:
            assert unicodedata.is_normalized("NFC", item.text)

    # The reader turns a decomposed "i" + ogonek into one NFC letter.
    assert _normalise("i\u0328") == "į"


def test_unchanged_articles_are_almost_identical(pdf_law, docx_law):
    pdf_articles = {item.number: item.text for item in pdf_law.articles}
    word_articles = {item.number: item.text for item in docx_law.articles}

    compared = 0
    for number, pdf_text in pdf_articles.items():
        if number in CHANGED_BY_XV_1058 or number not in word_articles:
            continue
        compared += 1
        similarity = word_similarity(pdf_text, word_articles[number])
        assert similarity >= 0.98, (
            f"unchanged article {number} differs too much "
            f"(similarity {similarity:.3f})"
        )

    assert compared == 219


def test_language_detection_with_quoted_lithuanian_term():
    assert detect_language(
        "What is 'išeitinė išmoka' and when is it paid?"
    ) == "en"
    assert detect_language(
        "How long is paternity leave for a father?"
    ) == "en"
    assert detect_language("Koks yra maksimalus išbandymo terminas?") == "lt"
    assert detect_language("Kiek trunka tėvystės atostogos?") == "lt"
    assert detect_language(
        "Ar darbdavys privalo leisti darbuotojui dirbti nuotoliniu būdu?"
    ) == "lt"


def test_quote_verification_ignores_line_breaks_and_spaces():
    retrieved = [
        {
            "article": "36",
            "text": (
                "36 straipsnis. Susitarimas dėl išbandymo\n"
                "1. Susitarimas dėl išbandymo galimas tik raštu.\n"
                "2. Išbandymo terminas negali būti ilgesnis kaip trys mėnesiai."
            ),
        }
    ]

    quote = "Išbandymo terminas negali būti ilgesnis kaip trys mėnesiai."
    assert verify_quote(quote, "36", retrieved) is True

    # A different article number is not accepted.
    assert verify_quote(quote, "35", retrieved) is False

    # A paraphrase is not an exact quote.
    assert verify_quote(
        "Išbandymo laikotarpis yra trys mėnesiai.", "36", retrieved
    ) is False

    answer = (
        "The probation period is three months [36].\n"
        'Evidence (quoted from the law):\n'
        f'[36] "{quote}"'
    )
    quotes = extract_quotes(answer, retrieved)
    assert len(quotes) == 1
    assert quotes[0]["article"] == "36"
    assert quotes[0]["verified"] is True


def test_paraphrased_quote_is_marked_not_verified():
    retrieved = [
        {"article": "133", "text": "133 straipsnis. Tėvystės atostogos\n30 dienų."}
    ]
    answer = 'Evidence:\n[133] "Paternity leave lasts 30 days."'
    quotes = extract_quotes(answer, retrieved)
    assert quotes[0]["verified"] is False


def test_search_defaults_are_plain_embedding():
    question = "How many days of annual leave does an employee get?"

    assert config.USE_WORD_LIST is False
    assert config.USE_KEYWORD_BONUS is False
    assert query_variants(question) == [question]

    settings = active_settings()
    assert settings["baseline"] is True
    assert settings["word_list"] is False
    assert settings["keyword_bonus"] is False

    # The optional word list still works when switched on.
    assert len(query_variants(question, use_word_list=True)) == 2

    # No glossary entries that exist only for one example question.
    assert "car tax" not in config.ENGLISH_TO_LITHUANIAN_TERMS
    assert "car" not in config.ENGLISH_TO_LITHUANIAN_TERMS
