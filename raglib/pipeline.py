from __future__ import annotations

import io
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import faiss
import requests

from raglib.answer import answer_question
from raglib.config import (
    CHUNKS_PATH,
    DEFAULT_TOP_K,
    DATA_DIR,
    EMBEDDING_MODEL,
    INDEX_PATH,
    OLLAMA_URL,
)
from raglib.index import add_documents, get_model, load_chunks, search
from raglib.ingest import iter_local_documents, read_url, source_record
from raglib.log import create_run_id, write_to_log

T = TypeVar("T")
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_stage(
    stage_name: str,
    stage_function: Callable[[], T],
    run_id: str,
) -> T:
    """Run one stage and log its result."""
    write_to_log(f"Starting stage: {stage_name}", run_id)
    try:
        result = stage_function()
    except Exception as error:
        write_to_log(
            f"FAILED stage: {stage_name} | "
            f"{type(error).__name__}: {error}",
            run_id,
        )
        raise
    write_to_log(f"Completed stage: {stage_name}", run_id)
    return result


def run_tests() -> bool:
    """Run all project unittest cases before starting the workflow."""
    loader = unittest.TestLoader()
    suite = loader.discover(
        start_dir=str(PROJECT_ROOT),
        pattern="test.py",
        top_level_dir=str(PROJECT_ROOT),
    )
    output = io.StringIO()
    result = unittest.TextTestRunner(
        stream=output,
        verbosity=2,
    ).run(suite)
    write_to_log(output.getvalue().strip())
    return result.wasSuccessful()


def run_pipeline(main_process: Callable[[], None]) -> int:
    """Run tests and validation, then invoke the main interactive process."""
    run_id = create_run_id()
    write_to_log("PIPELINE STARTED", run_id)
    if not run_tests():
        write_to_log("PIPELINE ABORTED: test suite failed.", run_id)
        return 1
    if not validate_pipeline():
        write_to_log("PIPELINE ABORTED: validation failed.", run_id)
        return 1
    write_to_log("VALIDATION PASSED", run_id)
    main_process()
    write_to_log("PIPELINE COMPLETED", run_id)
    return 0


def ingest_files(paths: list[Path], run_id: str) -> list[dict]:
    """Read supported local files and return source documents."""
    return run_stage(
        "Read local files",
        lambda: list(iter_local_documents(paths)),
        run_id,
    )


def validate_documents(documents: list[dict], run_id: str) -> list[dict]:
    """Validate extracted documents before transformation."""
    def check_documents() -> list[dict]:
        valid_documents = [
            document
            for document in documents
            if document.get("document_id")
            and document.get("source")
            and document.get("text", "").strip()
        ]
        if not valid_documents:
            raise ValueError("No valid documents were extracted.")
        return valid_documents

    return run_stage("Validate extracted documents", check_documents, run_id)


def transform_documents(documents: list[dict], run_id: str) -> int:
    """Create embeddings and update the search index."""
    model = run_stage("Load embedding model", get_model, run_id)
    return run_stage(
        "Transform documents and update index",
        lambda: add_documents(documents, model),
        run_id,
    )


def ingest_local_documents(paths: list[Path]) -> int:
    """Run local file ingestion, validation, and transformation."""
    run_id = create_run_id()
    documents = ingest_files(paths, run_id)
    if not documents:
        write_to_log("No supported documents found.", run_id)
        return 1

    documents = validate_documents(documents, run_id)
    count = transform_documents(documents, run_id)
    write_to_log(
        f"Ingested {len(documents)} document(s); "
        f"added {count} new chunk(s).",
        run_id,
    )
    return 0


def ingest_web_documents(urls: list[str]) -> int:
    """Coordinate web document ingestion."""
    run_id = create_run_id()
    documents = []
    for url in urls:
        text, title = run_stage(
            f"Fetch {url}",
            lambda url=url: read_url(url),
            run_id,
        )
        if text.strip():
            documents.append(source_record(text, title, url))
        else:
            write_to_log(f"Warning: no text extracted from {url}", run_id)

    if not documents:
        write_to_log("No usable web documents found.", run_id)
        return 1

    documents = validate_documents(documents, run_id)
    count = transform_documents(documents, run_id)
    write_to_log(
        f"Ingested {len(documents)} URL(s); added {count} new chunk(s).",
        run_id,
    )
    return 0


def answer_user_question(
    question: str,
    top_k: int = DEFAULT_TOP_K,
) -> int:
    """Coordinate retrieval and answer generation."""
    run_id = create_run_id()
    model = run_stage("Load embedding model", get_model, run_id)
    chunks = run_stage(
        "Retrieve relevant evidence",
        lambda: search(question, model, top_k=top_k),
        run_id,
    )
    if not chunks:
        write_to_log("No relevant evidence found.", run_id)
        return 0

    write_to_log("=== RETRIEVED EVIDENCE ===", run_id)
    for i, chunk in enumerate(chunks, start=1):
        write_to_log(
            f"[S{i}] score={chunk['score']:.3f} | "
            f"{chunk.get('document')} | {chunk.get('article_heading')}",
            run_id,
        )
        write_to_log(f"Source: {chunk.get('source')}", run_id)
        write_to_log(f"{chunk.get('text', '')[:1200]}", run_id)

    write_to_log("=== LLM ANSWER ===", run_id)
    try:
        answer = run_stage(
            "Generate answer",
            lambda: answer_question(question, chunks),
            run_id,
        )
    except requests.ConnectionError:
        write_to_log(
            "Could not connect to Ollama. Is it running? Try `ollama serve`.",
            run_id,
        )
        return 2
    except Exception as error:
        write_to_log(f"Answer generation failed: {error}", run_id)
        return 2

    write_to_log(answer, run_id)
    return 0


def verify_index() -> bool:
    """Check that the saved index and chunks are consistent."""
    if not INDEX_PATH.exists() or not CHUNKS_PATH.exists():
        return False
    try:
        index = faiss.read_index(str(INDEX_PATH))
        chunks = load_chunks()
    except (OSError, RuntimeError, ValueError):
        return False
    return index.ntotal == len(chunks)


def validate_pipeline() -> bool:
    """Check runtime prerequisites before starting a workflow."""
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        write_to_log(f"Pipeline validation failed: {error}")
        return False

    if not EMBEDDING_MODEL.strip():
        write_to_log("Pipeline validation failed: embedding model is not configured.")
        return False
    if not OLLAMA_URL.startswith(("http://", "https://")):
        write_to_log("Pipeline validation failed: Ollama URL is invalid.")
        return False
    return True
