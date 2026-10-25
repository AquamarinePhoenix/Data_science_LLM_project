"""Build, save, load and check the search index.

The index is deliberately simple:
  index/index.json      - information about every passage (article, title, ...)
  index/embeddings.npy  - one vector per passage, in the same order

The law is only a few hundred articles, so an in-memory search is enough.
No vector database is needed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import config
from chunks import make_chunks
from law import LawDocument, newest_document, read_all_laws
from ollama_client import embed_texts


def _sha256(path: Path) -> str:
    """Fingerprint a file, so we can notice when it changes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file_info(law: LawDocument, chunk_count: int) -> dict:
    return {
        "name": law.path.name,
        "valid_from": law.valid_from,
        "valid_to": law.valid_to,
        "article_count": len(law.articles),
        "chunk_count": chunk_count,
        "sha256": _sha256(law.path),
    }


def build_index(
    documents_dir: str | Path = config.DOCUMENTS_DIR,
    index_dir: str | Path = config.INDEX_DIR,
) -> dict:
    """Read all law files, embed every passage and save the index to disk."""
    documents_dir = Path(documents_dir)
    index_dir = Path(index_dir)

    laws = read_all_laws(documents_dir)
    laws.sort(key=lambda law: law.valid_from)

    print(f"Found {len(laws)} law file(s) in {documents_dir}:\n")

    all_chunks = []
    file_info = []

    for law in laws:
        chunks = make_chunks(law)
        all_chunks.extend(chunks)
        file_info.append(_file_info(law, len(chunks)))
        print(
            f"  {law.path.name}\n"
            f"    version: {law.valid_from} to {law.valid_to or '?'}\n"
            f"    articles: {len(law.articles)}, passages: {len(chunks)}"
        )

    newest = newest_document(laws)
    print(f"\nNewest version: {newest.valid_from} (from {newest.path.name})")
    print(f"Embedding {len(all_chunks)} passages with {config.EMBEDDING_MODEL}...")

    embeddings = embed_texts([chunk.text for chunk in all_chunks])

    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / "embeddings.npy", embeddings)

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "embedding_model": config.EMBEDDING_MODEL,
        "embedding_instruction": config.EMBEDDING_INSTRUCTION,
        "max_chunk_chars": config.MAX_CHUNK_CHARS,
        "newest_version": newest.valid_from,
        "files": file_info,
        "chunks": [asdict(chunk) for chunk in all_chunks],
    }

    with open(index_dir / "index.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    print(f"Saved index to {index_dir / 'index.json'}")
    print(f"Saved vectors to {index_dir / 'embeddings.npy'}")
    return metadata


def load_index(
    index_dir: str | Path = config.INDEX_DIR,
) -> tuple[dict, np.ndarray]:
    """Load the index from disk."""
    index_dir = Path(index_dir)
    metadata_path = index_dir / "index.json"
    embeddings_path = index_dir / "embeddings.npy"

    if not metadata_path.exists() or not embeddings_path.exists():
        raise FileNotFoundError(
            "The search index does not exist yet. "
            "Run: python app.py build-index"
        )

    with open(metadata_path, encoding="utf-8") as file:
        metadata = json.load(file)

    embeddings = np.load(embeddings_path)

    if metadata["embedding_model"] != config.EMBEDDING_MODEL:
        raise RuntimeError(
            "The index was built with a different embedding model "
            f"({metadata['embedding_model']}). Run: python app.py build-index"
        )

    if len(metadata["chunks"]) != len(embeddings):
        raise RuntimeError(
            "The index is broken: different numbers of passages and vectors. "
            "Run: python app.py build-index"
        )

    return metadata, embeddings


def index_problems(
    metadata: dict,
    documents_dir: str | Path = config.DOCUMENTS_DIR,
) -> list[str]:
    """Return a list of reasons why the index is out of date."""
    documents_dir = Path(documents_dir)
    problems = []

    if metadata.get("max_chunk_chars") != config.MAX_CHUNK_CHARS:
        problems.append("the chunk-size setting has changed")

    indexed = {info["name"]: info for info in metadata["files"]}
    current = {
        path.name: path
        for path in documents_dir.iterdir()
        if path.suffix.lower() in {".docx", ".pdf"} and not path.name.startswith("~$")
    }

    for name, info in indexed.items():
        path = current.get(name)
        if path is None:
            problems.append(f"{name} was removed from documents/")
        elif _sha256(path) != info["sha256"]:
            problems.append(f"{name} has changed")

    for name in current:
        if name not in indexed:
            problems.append(f"{name} is new in documents/")

    return problems


def list_versions(metadata: dict) -> list[dict]:
    """Return the versions stored in the index, oldest first."""
    return sorted(metadata["files"], key=lambda info: info["valid_from"])
