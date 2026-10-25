"""Turn articles into smaller passages ("chunks") for the search index.

Most articles fit into one passage.  Very long articles are split at legal
paragraph boundaries (and then at sentence boundaries if a single paragraph is
still too long).  Every piece repeats the article number and title, so a
retrieved piece can always be traced back to its article and version.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import config
from law import LawDocument


@dataclass
class Chunk:
    """One searchable piece of an article."""

    chunk_id: str
    article_number: str
    title: str
    text: str
    chunk_index: int
    chunk_count: int
    source_file: str
    valid_from: str
    valid_to: str


def _split_long_paragraph(text: str, limit: int) -> list[str]:
    """Split one very long paragraph after sentences."""
    sentences = re.split(r"(?<=[.;:])\s+", text)
    pieces: list[str] = []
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
                pieces.append(sentence[start : start + limit].strip())
            current = ""
        else:
            current = sentence

    if current:
        pieces.append(current)

    return [piece for piece in pieces if piece]


def split_into_pieces(text: str, limit: int) -> list[str]:
    """Split text into pieces of at most `limit` characters.

    We first try to keep whole law paragraphs together.  A paragraph that is
    itself too long is split after a full stop, semicolon or colon.
    """
    if len(text) <= limit:
        return [text]

    paragraphs = [
        paragraph.strip()
        for paragraph in text.split("\n")
        if paragraph.strip()
    ]
    pieces: list[str] = []
    current: list[str] = []
    current_length = 0

    for paragraph in paragraphs:
        added_length = len(paragraph) + (1 if current else 0)

        if current_length + added_length <= limit:
            current.append(paragraph)
            current_length += added_length
            continue

        if current:
            pieces.append("\n".join(current))
            current = []
            current_length = 0

        if len(paragraph) > limit:
            pieces.extend(_split_long_paragraph(paragraph, limit))
        else:
            current = [paragraph]
            current_length = len(paragraph)

    if current:
        pieces.append("\n".join(current))

    return [piece for piece in pieces if piece]


def make_chunks(law: LawDocument) -> list[Chunk]:
    """Make chunks for all articles of one law version."""
    chunks: list[Chunk] = []

    for article in law.articles:
        pieces = split_into_pieces(article.text, config.MAX_CHUNK_CHARS)
        chunk_count = len(pieces)

        for index, piece in enumerate(pieces):
            # Keep the article heading in every piece.  This helps both the
            # embedding model and the answer model see which article it is.
            heading = f"{article.number} straipsnis."
            if article.title:
                heading += f" {article.title}"
            text = f"{heading}\n{piece}"

            chunks.append(
                Chunk(
                    chunk_id=f"{law.valid_from}:{article.number}:{index}",
                    article_number=article.number,
                    title=article.title,
                    text=text,
                    chunk_index=index,
                    chunk_count=chunk_count,
                    source_file=article.source_file,
                    valid_from=article.valid_from,
                    valid_to=article.valid_to,
                )
            )

    return chunks
