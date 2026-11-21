"""Save and load the search index of one embedding model, and check that it is current."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from raglib import config
from raglib.articles import LawVersion, newest_version
from raglib.ingest import find_law_files
from raglib.log import timestamp_now

METADATA_FILE_NAME = "index.json"
EMBEDDINGS_FILE_NAME = "embeddings.npy"
SAFE_FOLDER_CHARACTERS = "-_."


def index_folder(
    embedding_model: str,
    index_dir: Path | None = None,
    document_language: str = "lt",
) -> Path:
    """Folder of one embedding model, for example qwen3-embedding:0.6b -> qwen3-embedding_0.6b."""
    if index_dir is None:
        index_dir = config.INDEX_DIR

    safe_name = ""
    for character in embedding_model:
        if character.isalnum() or character in SAFE_FOLDER_CHARACTERS:
            safe_name += character
        else:
            safe_name += "_"
    if document_language == "lt":
        return index_dir / safe_name
    return index_dir / f"{safe_name}__{document_language}"


def build_index_command(embedding_model: str) -> str:
    return f"python main.py build-index --embedding-model {embedding_model}"


def file_fingerprint(path: Path) -> str:
    """Hash of the file content, so a change is noticed."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def count_chunks_of_law(law: LawVersion, chunks: list[dict]) -> int:
    count = 0
    for chunk in chunks:
        if chunk["source_file"] == law.path.name:
            count += 1
    return count


def make_file_info(law: LawVersion, chunk_count: int) -> dict:
    return {
        "name": law.path.name,
        "valid_from": law.valid_from,
        "valid_to": law.valid_to,
        "article_count": len(law.articles),
        "chunk_count": chunk_count,
        "sha256": file_fingerprint(law.path),
    }


def make_metadata(
    embedding_model: str,
    laws: list[LawVersion],
    chunks: list[dict],
    document_language: str = "lt",
) -> dict:
    files = []
    for law in sorted(laws, key=lambda law: law.valid_from):
        files.append(make_file_info(law, count_chunks_of_law(law, chunks)))

    return {
        "created_at": timestamp_now(),
        "embedding_model": embedding_model,
        "document_language": document_language,
        "max_chunk_chars": config.MAX_CHUNK_CHARS,
        "newest_version": newest_version(laws).valid_from,
        "files": files,
        "chunks": chunks,
    }


def save_index(
    embedding_model: str,
    laws: list[LawVersion],
    chunks: list[dict],
    embeddings: np.ndarray,
    index_dir: Path | None = None,
    document_language: str = "lt",
) -> dict:
    """Write index.json and embeddings.npy into the folder of this embedding model."""
    metadata = make_metadata(embedding_model, laws, chunks, document_language)

    folder = index_folder(embedding_model, index_dir, document_language)
    folder.mkdir(parents=True, exist_ok=True)
    metadata_path = folder / METADATA_FILE_NAME
    embeddings_path = folder / EMBEDDINGS_FILE_NAME

    np.save(embeddings_path, embeddings)
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    print(f"Index written to {metadata_path}")
    print(f"Vectors written to {embeddings_path}")
    return metadata


def load_index(
    embedding_model: str,
    index_dir: Path | None = None,
    document_language: str = "lt",
) -> tuple[dict, np.ndarray]:
    """Load the index of one embedding model from disk."""
    folder = index_folder(embedding_model, index_dir, document_language)
    metadata_path = folder / METADATA_FILE_NAME
    embeddings_path = folder / EMBEDDINGS_FILE_NAME
    build_command = build_index_command(embedding_model)

    if not metadata_path.exists() or not embeddings_path.exists():
        raise FileNotFoundError(
            f"There is no index for embedding model '{embedding_model}' yet. "
            f"Build it with: {build_command}"
        )

    with open(metadata_path, encoding="utf-8") as file:
        metadata = json.load(file)

    if metadata.get("document_language", "lt") != document_language:
        raise RuntimeError(
            f"{folder} was built for {metadata.get('document_language', 'lt')} documents, "
            f"not {document_language}."
        )
    embeddings = np.load(embeddings_path)

    if metadata["embedding_model"] != embedding_model:
        raise RuntimeError(
            f"{folder} was built for '{metadata['embedding_model']}', not '{embedding_model}'. "
            f"Rebuild it with: {build_command}"
        )

    if len(metadata["chunks"]) != len(embeddings):
        raise RuntimeError(
            f"The index in {folder} is broken: it has a different number of passages "
            f"and vectors. Rebuild it with: {build_command}"
        )

    return metadata, embeddings


def find_index_problems(
    metadata: dict,
    docs_dir: Path | None = None,
    document_language: str = "lt",
) -> list[str]:
    """Return the reasons why the index is out of date."""
    if docs_dir is None:
        docs_dir = config.DOCS_DIR
    problems = []
    if metadata.get("document_language", "lt") != document_language:
        problems.append(
            f"the index language is {metadata.get('document_language', 'lt')}, "
            f"not {document_language}"
        )

    if metadata["max_chunk_chars"] != config.MAX_CHUNK_CHARS:
        problems.append("the chunk size setting is different")

    current_files = {}
    for path in find_law_files(docs_dir, document_language):
        current_files[path.name] = path

    indexed_names = []
    for info in metadata["files"]:
        name = info["name"]
        indexed_names.append(name)
        if name not in current_files:
            problems.append(f"the file {name} is gone from {docs_dir.name}/")
        elif file_fingerprint(current_files[name]) != info["sha256"]:
            problems.append(f"{name} is different now")

    for name in current_files:
        if name not in indexed_names:
            problems.append(f"{docs_dir.name}/ has a new file, {name}")

    return problems


def list_versions(metadata: dict) -> list[dict]:
    """Return the law versions stored in the index, oldest first."""
    return sorted(metadata["files"], key=lambda info: info["valid_from"])
