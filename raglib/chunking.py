from __future__ import annotations
import re
from raglib.config import CHUNK_CHARS, CHUNK_OVERLAP_CHARS
from raglib.ingest import stable_id

ARTICLE_RE = re.compile(
    r"(?im)^\s*((?:\d{1,4}\s*)?straipsnis|(?:\d{1,4}\s*)?straipsn\w*|Article\s+\d+|§\s*\d+)\b[^\n]*"
)

def split_articles(text: str) -> list[tuple[str, str]]:
    matches = list(ARTICLE_RE.finditer(text))
    if not matches:
        return [("", text)] if text.strip() else []
    parts = []
    if text[:matches[0].start()].strip():
        parts.append(("Preamble", text[:matches[0].start()].strip()))
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        heading = match.group(0).strip()
        body = text[match.start():end].strip()
        parts.append((heading, body))
    return parts

def split_by_size(text: str, max_chars: int, overlap: int) -> list[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            candidates = [text.rfind("\n\n", start, end), text.rfind(". ", start, end), text.rfind("; ", start, end)]
            boundary = max(candidates)
            if boundary > start + max_chars // 2:
                end = boundary + (2 if text[boundary:boundary+2] in {". ", "; "} else 0)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks

def make_chunks(document: dict, max_chars: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP_CHARS) -> list[dict]:
    result = []
    for article_heading, article_text in split_articles(document["text"]):
        pieces = split_by_size(article_text, max_chars, overlap)
        for part_index, piece in enumerate(pieces):
            article_num = None
            m = re.search(r"(?i)(\d{1,4})\s*straips", article_heading)
            if not m:
                m = re.search(r"(?i)Article\s+(\d+)", article_heading)
            if m:
                article_num = m.group(1)
            chunk_id = stable_id(piece, document["source"] + article_heading + str(part_index))
            result.append({
                "chunk_id": chunk_id,
                "document_id": document["document_id"],
                "document": document["document"],
                "source": document["source"],
                "language": document.get("language", "unknown"),
                "retrieved_at": document.get("retrieved_at"),
                "article_heading": article_heading or None,
                "article_number": article_num,
                "part": part_index + 1,
                "text": piece,
            })
    return result