"""Small tests for text helpers that do not need Ollama."""

from __future__ import annotations

from pathlib import Path

import pytest

from answer import detect_language
from chunks import make_chunks
from law import read_all_laws, select_document
from search import keyword_overlap, query_variants

DOCUMENTS_DIR = Path(__file__).resolve().parents[1] / "documents"


@pytest.fixture(scope="module")
def laws():
    return read_all_laws(DOCUMENTS_DIR)


def test_detect_language():
    assert detect_language("Koks yra maksimalus išbandymo terminas?") == "lt"
    assert detect_language("How many days of annual leave does an employee get?") == "en"


def test_english_question_gets_lithuanian_keywords_when_enabled():
    variants = query_variants(
        "How many days of annual leave does an employee get?",
        use_word_list=True,
    )
    assert len(variants) == 2
    assert "kasmetinės atostogos" in variants[1]
    assert "darbuotojas" in variants[1]


def test_keyword_overlap_finds_remote_work_rule(laws):
    law = next(item for item in laws if item.path.suffix == ".pdf")
    chunks = make_chunks(law)
    remote = next(
        chunk
        for chunk in chunks
        if chunk.article_number == "52" and chunk.chunk_index == 0
    )
    question = (
        "Ar darbdavys privalo leisti darbuotojui dirbti nuotoliniu būdu, "
        "jei darbuotojas augina vaiką iki aštuonerių metų?"
    )
    assert keyword_overlap(question, remote.text) >= 0.5


def test_unknown_version_gives_clear_error(laws):
    with pytest.raises(ValueError, match="Available versions"):
        select_document(laws, "1999-01-01")
