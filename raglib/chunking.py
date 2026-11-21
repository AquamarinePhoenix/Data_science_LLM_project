from __future__ import annotations

import re

from raglib import config
from raglib.articles import LawVersion

SENTENCE_END = re.compile(r"(?<=[.;:])\s+")


def split_long_paragraph(text: str, limit: int) -> list[str]:
    """Split one very long paragraph after its sentences."""
    sentences = SENTENCE_END.split(text)
    pieces = []
    current = ""

    for sentence in sentences:
        if len(current) + len(sentence) + 1 <= limit:
            current = (current + " " + sentence).strip()
            continue

        if current:
            pieces.append(current)

        if len(sentence) > limit:
            # A rare, extremely long "sentence": cut it into fixed pieces.
            for start in range(0, len(sentence), limit):
                pieces.append(sentence[start:start + limit].strip())
            current = ""
        else:
            current = sentence

    if current:
        pieces.append(current)

    return [piece for piece in pieces if piece]


def split_text_into_pieces(text: str, limit: int) -> list[str]:
    """Split text into pieces of at most `limit` characters, keeping paragraphs together."""
    if len(text) <= limit:
        return [text]

    paragraphs = []
    for line in text.split("\n"):
        if line.strip():
            paragraphs.append(line.strip())

    pieces = []
    current = []
    current_length = 0

    for paragraph in paragraphs:
        added_length = len(paragraph)
        if current:
            added_length += 1

        if current_length + added_length <= limit:
            current.append(paragraph)
            current_length += added_length
            continue

        if current:
            pieces.append("\n".join(current))
            current = []
            current_length = 0

        if len(paragraph) > limit:
            pieces.extend(split_long_paragraph(paragraph, limit))
        else:
            current = [paragraph]
            current_length = len(paragraph)

    if current:
        pieces.append("\n".join(current))

    return [piece for piece in pieces if piece]


def make_chunks(law: LawVersion, document_language: str = "lt") -> list[dict]:
    """Make the passages of all articles of one law version."""
    chunks = []

    for article in law.articles:
        pieces = split_text_into_pieces(article.text, config.MAX_CHUNK_CHARS)

        # Every passage repeats the heading, so it names its article on its own.
        if document_language == "en":
            heading = f"Article {article.number}."
        else:
            heading = f"{article.number} straipsnis."
        if article.title:
            heading += f" {article.title}"

        for piece_index, piece in enumerate(pieces):
            chunks.append({
                "chunk_id": f"{law.valid_from}:{article.number}:{piece_index}",
                "article_number": article.number,
                "title": article.title,
                "text": f"{heading}\n{piece}",
                "chunk_index": piece_index,
                "chunk_count": len(pieces),
                "source_file": article.source_file,
                "valid_from": article.valid_from,
                "valid_to": article.valid_to,
            })

    return chunks


def make_chunks_for_laws(laws: list[LawVersion], document_language: str = "lt") -> list[dict]:
    """Make the passages of every law version, oldest version first."""
    chunks = []
    for law in sorted(laws, key=lambda law: law.valid_from):
        chunks.extend(make_chunks(law, document_language))
    return chunks
