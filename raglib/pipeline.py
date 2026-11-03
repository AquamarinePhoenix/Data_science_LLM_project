"""The recipe of the program. Every step runs here, in order, as a numbered logged stage.

Build the index: 1. read law files -> 2. split into passages -> 3. embed -> 4. save index.
Ask a question:  1. search -> 2. ask the answer model -> 3. check quotes -> 4. save record.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import numpy as np

from raglib import config
from raglib.answer import ask_answer_model
from raglib.articles import LawVersion, newest_version, read_all_laws
from raglib.chunking import make_chunks_for_laws
from raglib.index import build_index_command, find_index_problems, load_index, save_index
from raglib.log import append_record, create_run_id, save_results, timestamp_now, write_to_log
from raglib.models import full_model_name
from raglib.ollama_client import embed_texts, uses_instruction
from raglib.quotes import check_quotes
from raglib.search import search, search_settings

T = TypeVar("T")

LANGUAGE_NAMES = {"en": "English", "lt": "Lithuanian"}


def run_stage(stage_name: str, stage_function: Callable[[], T], run_id: str) -> T:
    """Run one stage and log its result."""
    write_to_log(f"Starting stage: {stage_name}", run_id)
    try:
        result = stage_function()
    except Exception as error:
        write_to_log(
            f"FAILED stage: {stage_name} | {type(error).__name__}: {error}",
            run_id,
        )
        raise
    write_to_log(f"Completed stage: {stage_name}", run_id)
    return result


def make_run_settings(
    answer_model: str | None = None,
    embedding_model: str | None = None,
    valid_from: str | None = None,
    use_word_list: bool | None = None,
    use_keyword_bonus: bool | None = None,
) -> dict:
    """Fill every missing choice from config. The steps never read models from config."""
    if answer_model is None:
        answer_model = config.ANSWER_MODEL
    if embedding_model is None:
        embedding_model = config.EMBEDDING_MODEL
    if valid_from is None:
        valid_from = config.LAW_VALID_FROM
    if use_word_list is None:
        use_word_list = config.USE_WORD_LIST
    if use_keyword_bonus is None:
        use_keyword_bonus = config.USE_KEYWORD_BONUS

    return {
        "answer_model": full_model_name(answer_model),
        "embedding_model": full_model_name(embedding_model),
        "valid_from": valid_from,
        "use_word_list": use_word_list,
        "use_keyword_bonus": use_keyword_bonus,
    }


def load_checked_index(embedding_model: str) -> tuple[dict, np.ndarray]:
    metadata, embeddings = load_index(embedding_model)
    problems = find_index_problems(metadata)
    if problems:
        details = "\n  - ".join(problems)
        raise RuntimeError(
            f"The search index is out of date:\n  - {details}\n"
            f"Rebuild it with: {build_index_command(embedding_model)}"
        )
    return metadata, embeddings


# --- Build the index ---

def print_laws_found(laws: list[LawVersion]) -> None:
    print(f"Read {len(laws)} law file(s):")
    for law in sorted(laws, key=lambda law: law.valid_from):
        print(
            f"  {law.path.name}\n"
            f"    valid {law.valid_from} to {law.valid_to or '?'}, "
            f"{len(law.articles)} articles"
        )
    newest = newest_version(laws)
    print(f"Newest version: {newest.valid_from} (from {newest.path.name})")


def build_search_index(embedding_model: str) -> dict:
    """Read the law files, split them into passages, embed them and save the index."""
    run_id = create_run_id()

    laws = run_stage("1. Read law files", lambda: read_all_laws(config.DOCS_DIR), run_id)
    print_laws_found(laws)

    chunks = run_stage("2. Split into passages", lambda: make_chunks_for_laws(laws), run_id)

    texts = [chunk["text"] for chunk in chunks]
    print(f"Sending {len(texts)} passages to {embedding_model}...")
    embeddings = run_stage(
        "3. Embed passages", lambda: embed_texts(texts, embedding_model), run_id
    )

    return run_stage(
        "4. Save index",
        lambda: save_index(embedding_model, laws, chunks, embeddings),
        run_id,
    )


# --- Ask a question ---

def search_with_settings(
    question: str,
    run_settings: dict,
    metadata: dict,
    embeddings: np.ndarray,
) -> tuple[dict, list[dict], list[str]]:
    """Search with the models, version and options chosen for this run."""
    return search(
        question,
        metadata,
        embeddings,
        run_settings["embedding_model"],
        valid_from=run_settings["valid_from"],
        use_word_list=run_settings["use_word_list"],
        use_keyword_bonus=run_settings["use_keyword_bonus"],
    )


def mark_used_passages(retrieved: list[dict], used_passages: list[dict]) -> list[dict]:
    """Copies of the retrieved passages that say whether each one fitted into the prompt."""
    used_ids = set()
    for item in used_passages:
        used_ids.add(item["chunk_id"])

    marked = []
    for item in retrieved:
        marked_item = dict(item)
        marked_item["used_in_prompt"] = item["chunk_id"] in used_ids
        marked.append(marked_item)
    return marked


def count_tokens(ollama_response: dict) -> dict:
    prompt_tokens = ollama_response.get("prompt_eval_count", 0)
    answer_tokens = ollama_response.get("eval_count", 0)
    return {
        "prompt": prompt_tokens,
        "answer": answer_tokens,
        "total": prompt_tokens + answer_tokens,
    }


def make_record(
    question: str,
    run_settings: dict,
    metadata: dict,
    version: dict,
    retrieved: list[dict],
    retrieval_queries: list[str],
    checked_result: dict,
    elapsed_seconds: float,
    mode: str,
    question_id: str | None,
    expected_articles: list[str] | None,
) -> dict:
    """Everything about one question, so runs with different models can be compared later."""
    embedding_model = run_settings["embedding_model"]
    retrieval_settings = search_settings(
        run_settings["use_word_list"], run_settings["use_keyword_bonus"]
    )
    embedding_instruction = None
    if uses_instruction(embedding_model):
        embedding_instruction = config.EMBEDDING_INSTRUCTION

    return {
        "timestamp": timestamp_now(),
        "mode": mode,
        "question_id": question_id,
        "question": question,
        "language": checked_result["language"],
        "expected_articles": expected_articles,
        "retrieval_queries": retrieval_queries,
        "retrieval_settings": retrieval_settings,
        "version": {
            "valid_from": version["valid_from"],
            "valid_to": version["valid_to"],
            "source_file": version["name"],
        },
        "retrieved": mark_used_passages(retrieved, checked_result["used_passages"]),
        "answer": checked_result["answer"],
        "quotes": checked_result["quotes"],
        "notice": checked_result["notice"],
        "models": {"answer": run_settings["answer_model"], "embedding": embedding_model},
        "settings": {
            "top_k": config.TOP_K,
            "keyword_weight": retrieval_settings["keyword_weight"],
            "temperature": config.TEMPERATURE,
            "top_p": config.TOP_P,
            "seed": config.SEED,
            "num_ctx": config.NUM_CTX,
            "num_predict": config.NUM_PREDICT,
            "max_context_chars": config.MAX_CONTEXT_CHARS,
            "max_chunk_chars": config.MAX_CHUNK_CHARS,
            "embedding_instruction": embedding_instruction,
            "use_word_list": run_settings["use_word_list"],
            "use_keyword_bonus": run_settings["use_keyword_bonus"],
        },
        "tokens": count_tokens(checked_result["ollama_response"]),
        "elapsed_seconds": round(elapsed_seconds, 2),
        "index_created_at": metadata["created_at"],
        "prompt_chars": len(checked_result["prompt"]),
    }


def ask_question(
    question: str,
    run_settings: dict,
    metadata: dict,
    embeddings: np.ndarray,
    mode: str = "ask",
    question_id: str | None = None,
    expected_articles: list[str] | None = None,
) -> dict:
    """Search, ask the answer model, check its quotes, then save the full record."""
    run_id = create_run_id()
    answer_model = run_settings["answer_model"]
    started = time.perf_counter()

    version, retrieved, retrieval_queries = run_stage(
        "1. Search",
        lambda: search_with_settings(question, run_settings, metadata, embeddings),
        run_id,
    )
    answer_result = run_stage(
        "2. Ask the answer model",
        lambda: ask_answer_model(question, retrieved, version, answer_model),
        run_id,
    )
    checked_result = run_stage(
        "3. Check quotes",
        lambda: check_quotes(question, answer_result, answer_model),
        run_id,
    )
    elapsed_seconds = time.perf_counter() - started

    record = make_record(
        question,
        run_settings,
        metadata,
        version,
        retrieved,
        retrieval_queries,
        checked_result,
        elapsed_seconds,
        mode,
        question_id,
        expected_articles,
    )
    run_stage("4. Save record", lambda: append_record(record), run_id)
    return record


# --- Example questions ---

def read_example_questions() -> list[dict]:
    with open(config.EXAMPLES_FILE, encoding="utf-8") as file:
        return json.load(file)


def unique_articles(retrieved: list[dict]) -> list[str]:
    """Article numbers in retrieval order, each once."""
    numbers = []
    for item in retrieved:
        if item["article"] not in numbers:
            numbers.append(item["article"])
    return numbers


def is_hit(expected_articles: list[str], retrieved_articles: list[str]) -> bool | None:
    """None when the question has no answer in the Code."""
    if not expected_articles:
        return None
    for article in expected_articles:
        if article in retrieved_articles:
            return True
    return False


def hit_text(hit: bool | None) -> str:
    if hit is None:
        return "n/a"
    if hit:
        return "yes"
    return "no"


def print_examples_summary(records: list[dict]) -> None:
    print("\nSummary")
    print(f"{'id':<5} {'lang':<5} {'expected':<12} {'retrieved':<24} {'hit':<5}")
    for record in records:
        expected = record["expected_articles"]
        retrieved = unique_articles(record["retrieved"])
        hit = hit_text(is_hit(expected, retrieved))
        print(
            f"{record['question_id']:<5} {record['language']:<5} "
            f"{', '.join(expected) or 'none':<12} "
            f"{', '.join(retrieved) or 'none':<24} {hit:<5}"
        )


def run_examples(run_settings: dict) -> Path:
    """Ask every example question and save all records in one file."""
    run_id = create_run_id()
    examples = read_example_questions()
    metadata, embeddings = run_stage(
        "Load index",
        lambda: load_checked_index(run_settings["embedding_model"]),
        run_id,
    )

    records = []
    for example in examples:
        write_to_log(f"Example {example['id']}: {example['question']}", run_id)
        record = ask_question(
            example["question"],
            run_settings,
            metadata,
            embeddings,
            mode="examples",
            question_id=example["id"],
            expected_articles=example["expected_articles"],
        )
        records.append(record)

    print_examples_summary(records)

    data = {
        "created_at": timestamp_now(),
        "models": {
            "answer": run_settings["answer_model"],
            "embedding": run_settings["embedding_model"],
        },
        "settings": search_settings(
            run_settings["use_word_list"], run_settings["use_keyword_bonus"]
        ),
        "seed": config.SEED,
        "results": records,
    }
    path = save_results("examples", data)
    print(f"\nAll results are in {path}")
    return path


# --- Retrieval check (search only, no answer model) ---

def make_retrieval_row(example: dict, retrieved: list[dict], queries: list[str]) -> dict:
    articles = unique_articles(retrieved)
    return {
        "question_id": example["id"],
        "split": example.get("split", "development"),
        "language": example["language"],
        "topic": example.get("topic", ""),
        "question": example["question"],
        "expected_articles": example["expected_articles"],
        "retrieved_articles": articles,
        "hit_in_top_k": is_hit(example["expected_articles"], articles),
        "queries": queries,
        "retrieved": retrieved,
    }


def print_retrieval_row(row: dict) -> None:
    expected_text = ", ".join(row["expected_articles"]) or "none"
    retrieved_text = ", ".join(row["retrieved_articles"])
    print(
        f"[{row['question_id']}] {row['language']} expected {expected_text:<6} "
        f"| top {config.TOP_K}: {retrieved_text:<24} | hit: {hit_text(row['hit_in_top_k'])}"
    )


def count_hits_by_language(rows: list[dict]) -> dict:
    totals = {}
    for language in LANGUAGE_NAMES:
        language_rows = []
        for row in rows:
            if row["language"] == language:
                language_rows.append(row)

        answerable = []
        for row in language_rows:
            if row["expected_articles"]:
                answerable.append(row)

        hits = 0
        for row in answerable:
            if row["hit_in_top_k"]:
                hits += 1

        totals[language] = {
            "questions": len(language_rows),
            "answerable": len(answerable),
            "hits": hits,
            "not_in_code": len(language_rows) - len(answerable),
        }
    return totals


def print_hit_totals(totals: dict) -> None:
    print(f"\nSummary (expected article in the top {config.TOP_K})")
    print(f"{'language':<10} {'questions':<10} {'answerable':<11} {'hits':<10}")
    for language, name in LANGUAGE_NAMES.items():
        row = totals[language]
        extra = ""
        if row["not_in_code"]:
            extra = f"  ({row['not_in_code']} not in the Code)"
        print(
            f"{name:<10} {row['questions']:<10} {row['answerable']:<11} "
            f"{row['hits']}/{row['answerable']}{extra}"
        )


def run_retrieval_check(run_settings: dict) -> Path:
    """Search every example question and count whether the expected article is in the top k."""
    run_id = create_run_id()
    examples = read_example_questions()
    metadata, embeddings = run_stage(
        "Load index",
        lambda: load_checked_index(run_settings["embedding_model"]),
        run_id,
    )

    rows = []
    version = None
    for example in examples:
        version, retrieved, queries = search_with_settings(
            example["question"], run_settings, metadata, embeddings
        )
        row = make_retrieval_row(example, retrieved, queries)
        print_retrieval_row(row)
        rows.append(row)

    totals = count_hits_by_language(rows)
    print_hit_totals(totals)

    data = {
        "created_at": timestamp_now(),
        "models": {"embedding": run_settings["embedding_model"]},
        "settings": search_settings(
            run_settings["use_word_list"], run_settings["use_keyword_bonus"]
        ),
        "version": version,
        "totals": totals,
        "results": rows,
    }
    path = save_results("retrieval", data)
    print(f"\nRetrieval results are in {path}")
    return path
