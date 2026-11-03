from __future__ import annotations

from pathlib import Path

from raglib import chunking, config
from raglib.articles import Article, LawVersion, read_all_laws
from raglib.chunking import make_chunks, split_text_into_pieces

CHUNK_KEYS = {
    "chunk_id", "article_number", "title", "text", "chunk_index",
    "chunk_count", "source_file", "valid_from", "valid_to",
}


def make_law(*articles: Article) -> LawVersion:
    return LawVersion(
        path=Path("law_2026-01-01.docx"),
        valid_from="2026-01-01",
        valid_to="2026-12-31",
        articles=list(articles),
    )


def make_article(number: str, title: str, text: str) -> Article:
    return Article(number, title, text, "law_2026-01-01.docx", "2026-01-01", "2026-12-31")


def test_short_text_stays_one_piece():
    assert split_text_into_pieces("Trumpas tekstas.", 100) == ["Trumpas tekstas."]


def test_long_text_is_split_at_paragraph_boundaries():
    paragraphs = ["a" * 40, "b" * 40, "c" * 40]
    pieces = split_text_into_pieces("\n".join(paragraphs), 90)
    assert pieces == ["a" * 40 + "\n" + "b" * 40, "c" * 40]


def test_long_paragraph_is_split_at_sentences():
    text = "Pirmas sakinys yra čia. Antras sakinys yra čia. Trečias sakinys yra čia."
    pieces = split_text_into_pieces(text, 30)
    assert len(pieces) > 1
    assert pieces[0] == "Pirmas sakinys yra čia."
    assert " ".join(pieces) == text


def test_no_piece_is_longer_than_the_limit():
    text = "\n".join(["Sakinys vienas. Sakinys du. Sakinys trys."] * 20)
    pieces = split_text_into_pieces(text, 60)
    assert len(pieces) > 1
    assert all(len(piece) <= 60 for piece in pieces)


def test_short_article_is_one_chunk():
    law = make_law(make_article("5", "Pavadinimas", "Trumpas tekstas."))
    chunks = make_chunks(law)
    assert len(chunks) == 1
    assert chunks[0]["chunk_index"] == 0
    assert chunks[0]["chunk_count"] == 1


def test_chunk_has_exactly_the_agreed_keys():
    chunk = make_chunks(make_law(make_article("5", "Pavadinimas", "Tekstas.")))[0]
    assert set(chunk) == CHUNK_KEYS


def test_chunk_copies_article_and_version_information():
    chunk = make_chunks(make_law(make_article("5", "Pavadinimas", "Tekstas.")))[0]
    assert chunk["article_number"] == "5"
    assert chunk["title"] == "Pavadinimas"
    assert chunk["source_file"] == "law_2026-01-01.docx"
    assert chunk["valid_from"] == "2026-01-01"
    assert chunk["valid_to"] == "2026-12-31"


def test_chunk_id_is_valid_from_number_index():
    law = make_law(make_article("72¹", "Pavadinimas", "Tekstas."))
    assert make_chunks(law)[0]["chunk_id"] == "2026-01-01:72¹:0"


def test_every_chunk_text_starts_with_article_heading(monkeypatch):
    monkeypatch.setattr(config, "MAX_CHUNK_CHARS", 100)
    text = "\n".join(["Pastraipa su tekstu."] * 30)
    law = make_law(make_article("7", "Ilgas straipsnis", text))
    chunks = make_chunks(law)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk["text"].startswith("7 straipsnis. Ilgas straipsnis")


def test_long_article_gets_numbered_chunks(monkeypatch):
    monkeypatch.setattr(config, "MAX_CHUNK_CHARS", 100)
    text = "\n".join(["Pastraipa su tekstu."] * 20)
    chunks = make_chunks(make_law(make_article("7", "Ilgas", text)))
    count = len(chunks)
    assert count > 1
    assert [chunk["chunk_index"] for chunk in chunks] == list(range(count))
    assert all(chunk["chunk_count"] == count for chunk in chunks)
    assert chunks[-1]["chunk_id"] == f"2026-01-01:7:{count - 1}"


def test_article_171_of_the_real_docx_gives_several_chunks():
    laws = read_all_laws(config.DOCS_DIR)
    docx_law = next(law for law in laws if law.path.suffix == ".docx")
    chunks = [c for c in make_chunks(docx_law) if c["article_number"] == "171"]
    assert len(chunks) > 1
    assert all(c["text"].startswith("171 straipsnis.") for c in chunks)


def test_make_chunks_for_laws_joins_all_versions_oldest_first():
    old = LawVersion(
        Path("old_2026-01-01.docx"), "2026-01-01", "2026-06-30",
        [Article("1", "Senas", "Senas tekstas.", "old_2026-01-01.docx", "2026-01-01", "2026-06-30")],
    )
    new = LawVersion(
        Path("new_2026-07-01.docx"), "2026-07-01", "",
        [
            Article("1", "Naujas", "Naujas tekstas.", "new_2026-07-01.docx", "2026-07-01", ""),
            Article("2", "Kitas", "Kitas tekstas.", "new_2026-07-01.docx", "2026-07-01", ""),
        ],
    )
    chunks = chunking.make_chunks_for_laws([new, old])
    assert [chunk["valid_from"] for chunk in chunks] == ["2026-01-01", "2026-07-01", "2026-07-01"]
    assert [chunk["article_number"] for chunk in chunks] == ["1", "1", "2"]


def test_make_chunks_for_laws_gives_the_same_chunks_as_make_chunks_per_law():
    law = make_law(make_article("5", "Pavadinimas", "Trumpas tekstas."))
    assert chunking.make_chunks_for_laws([law]) == make_chunks(law)


def test_make_chunks_for_laws_without_laws_gives_no_chunks():
    assert chunking.make_chunks_for_laws([]) == []
