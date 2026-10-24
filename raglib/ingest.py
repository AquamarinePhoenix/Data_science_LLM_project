from __future__ import annotations
import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse
import fitz
import requests
from bs4 import BeautifulSoup
from docx import Document

SUPPORTED = {".txt", ".md", ".html", ".htm", ".pdf", ".docx"}
USER_AGENT = "LT-Labour-Law-RAG/0.1 (local research prototype)"


def stable_id(text: str, source: str) -> str:
    return hashlib.sha256((source + "\n" + text).encode("utf-8")).hexdigest()[:20]


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def html_to_text(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    for node in soup(["script", "style", "nav", "footer", "header", "noscript", "svg"]):
        node.decompose()
    pieces = []
    for node in soup.find_all(["h1", "h2", "h3", "p", "li", "article", "section"]):
        value = node.get_text(" ", strip=True)
        if value and (not pieces or pieces[-1] != value):
            pieces.append(value)
    text = "\n\n".join(pieces) if pieces else soup.get_text("\n", strip=True)
    return clean_text(text), title


def read_file(path: Path) -> tuple[str, str]:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return clean_text(path.read_text(encoding="utf-8", errors="replace")), path.stem
    if suffix in {".html", ".htm"}:
        html = path.read_text(encoding="utf-8", errors="replace")
        text, title = html_to_text(html)
        return text, title or path.stem
    if suffix == ".pdf":
        doc = fitz.open(path)
        text = "\n\n".join(page.get_text("text") for page in doc)
        return clean_text(text), path.stem
    if suffix == ".docx":
        doc = Document(path)
        text = "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
        return clean_text(text), path.stem
    raise ValueError(f"Unsupported file type: {path.suffix}")


def read_url(url: str, timeout: int = 30) -> tuple[str, str]:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Only http(s) URLs are allowed: {url}")
    response = requests.get(
        url,
        timeout=timeout,
        headers={"User-Agent": USER_AGENT},
    )
    response.raise_for_status()
    content_type = response.headers.get("content-type", "").lower()
    if "html" not in content_type and not response.text.lstrip().startswith("<"):
        raise ValueError(f"URL did not return HTML (content-type={content_type}); download and ingest the file locally.")
    text, title = html_to_text(response.text)
    return text, title or url


def source_record(text: str, title: str, source: str, language: str = "unknown") -> dict:
    return {
        "document_id": stable_id(text, source),
        "document": title,
        "source": source,
        "language": language,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "text": text,
    }


def iter_local_documents(paths: Iterable[Path]):
    for root in paths:
        if root.is_file():
            candidates = [root]
        elif root.is_dir():
            candidates = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)
        else:
            continue
        for path in candidates:
            if path.suffix.lower() not in SUPPORTED:
                continue
            text, title = read_file(path)
            if text:
                yield source_record(text, title, str(path.resolve()))
