"""The recipe of the program. Every step runs here, in order, as a numbered logged stage.

Build the index: 1. read law files -> 2. split into passages -> 3. embed -> 4. save index.
Ask a question: 1. learn mappings -> 2. primary embedding score -> 3. rerank -> 4. answer -> 5. check quotes -> 6. save.
Summary comparison: the English example questions, first without and then with the summary.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import numpy as np

from raglib import config
from raglib.answer import ask_answer_model, make_no_relevant_answer_result
from raglib.articles import LawVersion, newest_version, read_all_laws
from raglib.chunking import make_chunks_for_laws
from raglib.index import build_index_command, find_index_problems, load_index, save_index
from raglib.log import append_record, create_run_id, save_results, timestamp_now, write_to_log
from raglib.keyword_mapping import (
    adjust_query_for_legal_terms,
    append_keyword_mappings,
    deduplicate_keyword_mapping_file,
    extract_keyword_mappings,
)
from raglib.models import full_model_name
from raglib.ollama_client import embed_texts, uses_instruction
from raglib.quotes import check_quotes, cited_articles
from raglib.search import (
    primary_search,
    retrieval_is_low_confidence,
    search,
    search_settings,
    top_embedding_similarity,
)
from raglib.cross_encoder import rerank_results
from raglib.summary import check_summary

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


def write_answer_to_log(label: str, answer: str, run_id: str) -> None:
    """Write a model answer to the run log, keeping each line attributable to it."""
    lines = answer.strip().splitlines()
    if not lines:
        lines = [""]
    write_to_log(f"{label}: {lines[0]}", run_id)
    for line in lines[1:]:
        write_to_log(f"{label}: {line}", run_id)


def make_run_settings(
    answer_model: str | None = None,
    embedding_model: str | None = None,
    valid_from: str | None = None,
    use_word_list: bool | None = None,
    use_keyword_bonus: bool | None = None,
    use_cross_encoder: bool | None = None,
    document_language: str | None = None,
    use_summary: bool | None = None,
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
    if use_cross_encoder is None:
        use_cross_encoder = config.USE_CROSS_ENCODER
    if document_language is None:
        document_language = config.DOCUMENT_LANGUAGE
    if document_language not in {"lt", "en"}:
        raise ValueError("document_language must be 'lt' or 'en'.")
    if use_summary is None:
        use_summary = config.USE_SUMMARY

    return {
        "answer_model": full_model_name(answer_model),
        "embedding_model": full_model_name(embedding_model),
        "valid_from": valid_from,
        "use_word_list": use_word_list,
        "use_keyword_bonus": use_keyword_bonus,
        "use_cross_encoder": use_cross_encoder,
        "document_language": document_language,
        "use_summary": use_summary,
    }


def load_checked_index(
    embedding_model: str,
    document_language: str = "lt",
) -> tuple[dict, np.ndarray]:
    if document_language == "lt":
        metadata, embeddings = load_index(embedding_model)
        problems = find_index_problems(metadata)
    else:
        metadata, embeddings = load_index(
            embedding_model,
            document_language=document_language,
        )
        problems = find_index_problems(
            metadata,
            document_language=document_language,
        )
    if problems:
        details = "\n  - ".join(problems)
        raise RuntimeError(
            f"The search index is out of date:\n  - {details}\n"
            f"Rebuild it with: {build_index_command(embedding_model)}"
        )
    return metadata, embeddings


def ensure_document_index(
    embedding_model: str,
    document_language: str = "lt",
) -> tuple[dict, np.ndarray]:
    """Load a ready index, or build it and show already-done build stages otherwise."""
    try:
        metadata, embeddings = load_checked_index(
            embedding_model,
            document_language,
        )
    except (FileNotFoundError, RuntimeError) as error:
        print(f"{document_language.upper()} index needs setup: {error}")
        metadata = build_search_index(
            embedding_model,
            document_language,
        )
        metadata, embeddings = load_checked_index(
            embedding_model,
            document_language,
        )
        return metadata, embeddings

    print(f"1. Read law files (already did) [{document_language.upper()}]")
    print(f"2. Split into passages (already did) [{document_language.upper()}]")
    print(f"3. Embed passages (already did) [{document_language.upper()}]")
    print(f"4. Save index (already did) [{document_language.upper()}]")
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


def build_search_index(
    embedding_model: str,
    document_language: str = "lt",
) -> dict:
    """Read the law files, split them into passages, embed them and save the index."""
    run_id = create_run_id()

    laws = run_stage(
        "1. Read law files",
        lambda: read_all_laws(config.DOCS_DIR, document_language),
        run_id,
    )
    print_laws_found(laws)

    chunks = run_stage(
        "2. Split into passages",
        lambda: (
            make_chunks_for_laws(laws)
            if document_language == "lt"
            else make_chunks_for_laws(laws, document_language)
        ),
        run_id,
    )

    texts = [chunk["text"] for chunk in chunks]
    print(f"Sending {len(texts)} passages to {embedding_model}...")
    embeddings = run_stage(
        "3. Embed passages", lambda: embed_texts(texts, embedding_model), run_id
    )

    return run_stage(
        "4. Save index",
        lambda: save_index(
            embedding_model,
            laws,
            chunks,
            embeddings,
            document_language=document_language,
        ),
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
        use_cross_encoder=run_settings["use_cross_encoder"],
    )


def primary_search_with_settings(
    question: str,
    run_settings: dict,
    metadata: dict,
    embeddings: np.ndarray,
) -> tuple[dict, list[dict], list[str]]:
    """Run embedding and keyword primary scoring before optional reranking."""
    return primary_search(
        question,
        metadata,
        embeddings,
        run_settings["embedding_model"],
        valid_from=run_settings["valid_from"],
        use_word_list=run_settings["use_word_list"],
        use_keyword_bonus=run_settings["use_keyword_bonus"],
        use_cross_encoder=run_settings["use_cross_encoder"],
    )


def write_ranking_to_log(label: str, candidates: list[dict], run_id: str) -> None:
    """Write the article and relevant scores for a retrieval stage."""
    for item in candidates[: config.TOP_K]:
        embedding_score = item.get("embedding_score")
        score_text = ""
        if embedding_score is not None:
            score_text += f"embedding={float(embedding_score):.4f}"
        for score_name in ("lexical_score", "frequency_score", "distance_score"):
            score = item.get(score_name)
            if score is not None:
                score_text += (
                    f"{' ' if score_text else ''}"
                    f"{score_name.removesuffix('_score')}={float(score):.4f}"
                )
        cross_encoder_score = item.get("cross_encoder_score")
        if cross_encoder_score is not None:
            score_text += f"{' ' if score_text else ''}cross_encoder={float(cross_encoder_score):.4f}"
        write_to_log(
            f"{label}: article {item.get('article', '?')} | {score_text}",
            run_id,
        )


def write_top_passages_to_log(passages: list[dict], run_id: str) -> None:
    """Write the final top-k passages and their sources after the answer run."""
    write_to_log(
        f"Top {config.TOP_K} passages considered "
        f"({len(passages)} returned; best first):",
        run_id,
    )
    if not passages:
        write_to_log("No passages were retrieved.", run_id)
        return

    for rank, item in enumerate(passages, start=1):
        candidate = " <- MOST PROBABLE ANSWER CANDIDATE" if rank == 1 else ""
        write_to_log(
            f"Passage {rank}{candidate} | article {item['article']} | "
            f"{item['source_file']} | valid {item['valid_from']} to "
            f"{item['valid_to'] or '?'} | score {item['score']:.4f} | "
            f"chunk {item['chunk_id']}",
            run_id,
        )
        for line in item["text"].splitlines():
            write_to_log(f"  {line}", run_id)


def rerank_candidates_with_settings(
    question: str,
    candidates: list[dict],
    run_settings: dict,
    run_id: str,
) -> list[dict]:
    """Rerank primary candidates and keep the configured final top-k passages."""
    if run_settings["use_cross_encoder"]:
        reranked = rerank_results(question, candidates)
        write_ranking_to_log("Cross-encoder reranked", reranked, run_id)
        return reranked[: config.TOP_K]

    write_to_log("Cross-encoder reranking skipped: disabled", run_id)
    return candidates[: config.TOP_K]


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


def answer_output_stats(answer: str) -> dict:
    """Summarise the final answer text for logs and run comparisons."""
    paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n", answer) if paragraph.strip()]
    paragraph_lengths = [len(paragraph) for paragraph in paragraphs]
    sentences = [sentence.strip() for sentence in re.split(r"[.!?]+", answer) if sentence.strip()]
    return {
        "chars": len(answer),
        "words": len(answer.split()),
        "paragraph_count": len(paragraphs),
        "average_paragraph_chars": (
            round(sum(paragraph_lengths) / len(paragraph_lengths), 2)
            if paragraph_lengths
            else 0
        ),
        "max_paragraph_chars": max(paragraph_lengths, default=0),
        "sentence_count": len(sentences),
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
        run_settings["use_word_list"],
        run_settings["use_keyword_bonus"],
        run_settings["use_cross_encoder"],
    )
    retrieval_settings["top_embedding_score"] = top_embedding_similarity(retrieved)
    retrieval_settings["low_similarity"] = retrieval_is_low_confidence(retrieved)
    embedding_instruction = None
    if uses_instruction(embedding_model):
        embedding_instruction = config.EMBEDDING_INSTRUCTION

    recorded_passages = mark_used_passages(retrieved, checked_result["used_passages"])
    for rank, item in enumerate(recorded_passages, start=1):
        item["most_probable_answer_candidate"] = rank == 1

    return {
        "timestamp": timestamp_now(),
        "mode": mode,
        "question_id": question_id,
        "question": question,
        "language": checked_result["language"],
        "document_language": run_settings["document_language"],
        "expected_articles": expected_articles,
        "retrieval_queries": retrieval_queries,
        "retrieval_settings": retrieval_settings,
        "version": {
            "valid_from": version["valid_from"],
            "valid_to": version["valid_to"],
            "source_file": version["name"],
        },
        "retrieved": recorded_passages,
        "answer": checked_result["answer"],
        "quotes": checked_result["quotes"],
        "number_check": checked_result.get("number_check"),
        "output_check": checked_result.get("output_check"),
        "notice": checked_result["notice"],
        "models": {"answer": run_settings["answer_model"], "embedding": embedding_model},
        "settings": {
            "top_k": config.TOP_K,
            "keyword_weight": retrieval_settings["keyword_weight"],
            "thinking": False,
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
            "use_cross_encoder": run_settings["use_cross_encoder"],
            "use_summary": run_settings["use_summary"],
            "structured_output": config.STRUCTURED_OUTPUT,
            "summary_min_words": config.SUMMARY_MIN_WORDS,
            "summary_max_words": config.SUMMARY_MAX_WORDS,
        },
        "tokens": count_tokens(checked_result["ollama_response"]),
        "answer_output": answer_output_stats(checked_result["answer"]),
        "summary": check_summary(
            checked_result["answer"],
            checked_result["language"],
            run_settings["use_summary"],
            has_quote=len(checked_result["quotes"]) > 0,
        ),
        "original_answer": checked_result.get("original_answer", checked_result["answer"]),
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
    retrieve_only: bool = False,
) -> dict:
    """Retrieve passages and, unless requested otherwise, generate and check an answer."""
    run_id = create_run_id()
    write_to_log(f"Question: {question}", run_id)
    answer_model = run_settings["answer_model"]
    use_summary = run_settings["use_summary"]
    started = time.perf_counter()
    search_query = question

    if mode in {"ask", "chat"}:
        def learn_query_mappings() -> list[dict]:
            nonlocal search_query
            if retrieve_only:
                search_query, _ = adjust_query_for_legal_terms(question)
                if search_query != question:
                    write_to_log(
                        f"Adjusted query to legal terms: {search_query}",
                        run_id,
                    )
                return []

            print("Analyzing the query for keyword mappings...")
            mappings = extract_keyword_mappings(question, answer_model)
            if not mappings:
                removed = deduplicate_keyword_mapping_file()
                for duplicate in removed:
                    write_to_log(
                        "Deduplicated keyword mapping: removed duplicate "
                        f'for original_query "{duplicate.get("original_query", "")}".',
                        run_id,
                    )
                search_query, matched = adjust_query_for_legal_terms(question)
                if search_query != question:
                    write_to_log(
                        f"Adjusted query to legal terms: {search_query}",
                        run_id,
                    )
                print("No new keyword mappings found.")
                return []
            added = append_keyword_mappings(mappings)
            removed = deduplicate_keyword_mapping_file()
            for duplicate in removed:
                write_to_log(
                    "Deduplicated keyword mapping: removed duplicate "
                    f'for original_query "{duplicate.get("original_query", "")}".',
                    run_id,
                )
            search_query, matched = adjust_query_for_legal_terms(question)
            if search_query != question:
                write_to_log(
                    f"Adjusted query to legal terms: {search_query}",
                    run_id,
                )
            for mapping in added:
                print(
                    f'Added keyword mapping: '
                    f'"{mapping["original_query"]}" -> '
                    f'EN: "{mapping["keyword_mapped_en"]}", '
                    f'LT: "{mapping["keyword_mapped_lt"]}".'
                )
            if not added:
                print("No new keyword mappings; extracted mappings already exist.")
            return added

        run_stage(
            "1. Apply saved query mappings" if retrieve_only else "1. Learn query mappings",
            learn_query_mappings,
            run_id,
        )

    version, primary_candidates, retrieval_queries = run_stage(
        "2. Primary embedding score",
        lambda: primary_search_with_settings(
            search_query,
            run_settings,
            metadata,
            embeddings,
        ),
        run_id,
    )
    write_ranking_to_log(
        "Primary ranking",
        primary_candidates,
        run_id,
    )
    retrieved = run_stage(
        "3. Rerank with cross encoder",
        lambda: rerank_candidates_with_settings(
            search_query,
            primary_candidates,
            run_settings,
            run_id,
        ),
        run_id,
    )
    if retrieve_only:
        write_to_log(
            "Retrieve-only mode: answer generation and quote checking skipped.",
            run_id,
        )
        write_top_passages_to_log(retrieved, run_id)
        return {
            "retrieve_only": True,
            "question": question,
            "version": version,
            "retrieval_queries": retrieval_queries,
            "retrieved": retrieved,
        }

    if retrieval_is_low_confidence(retrieved):
        write_to_log(
            "Retrieval similarity is below the threshold "
            f"{config.RAG_MIN_VECTOR_SIMILARITY:.3f}; "
            "skipping the answer model.",
            run_id,
        )
        answer_result = run_stage(
            "4. Ask the answer model (skipped: low retrieval similarity)",
            lambda: make_no_relevant_answer_result(question),
            run_id,
        )
    else:
        answer_result = run_stage(
            "4. Ask the answer model",
            lambda: ask_answer_model(question, retrieved, version, answer_model, use_summary),
            run_id,
        )
    write_answer_to_log("Generated answer", answer_result["answer"], run_id)
    checked_result = run_stage(
        "5. Check quotes and numbers",
        lambda: check_quotes(question, answer_result, answer_model, use_summary),
        run_id,
    )
    write_answer_to_log("Final answer", checked_result["answer"], run_id)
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
    run_stage("6. Save record", lambda: append_record(record), run_id)
    write_top_passages_to_log(record["retrieved"], run_id)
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


def summary_column(summary: dict) -> str:
    """Text for the summary column, for example "34 ok" or "no quote"."""
    if summary["words"] is None:
        return summary["status"]
    return f"{summary['words']} {summary['status']}"


def print_examples_summary(records: list[dict]) -> None:
    print("\nSummary")
    print(f"{'id':<5} {'lang':<5} {'expected':<12} {'retrieved':<24} {'hit':<5} {'summary':<16}")
    for record in records:
        expected = record["expected_articles"]
        retrieved = unique_articles(record["retrieved"])
        hit = hit_text(is_hit(expected, retrieved))
        print(
            f"{record['question_id']:<5} {record['language']:<5} "
            f"{', '.join(expected) or 'none':<12} "
            f"{', '.join(retrieved) or 'none':<24} {hit:<5} "
            f"{summary_column(record['summary']):<16}"
        )


def run_examples(run_settings: dict) -> Path:
    """Ask every example question and save all records in one file."""
    run_id = create_run_id()
    examples = read_example_questions()
    metadata, embeddings = run_stage(
        "Load index",
        lambda: load_checked_index(
            run_settings["embedding_model"],
            run_settings["document_language"],
        ),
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


# --- Summary comparison (issue #18): the English questions without and with the summary ---

def english_examples(examples: list[dict]) -> list[dict]:
    """Keep the English questions, because the summary is only for English answers."""
    english = []
    for example in examples:
        if example["language"] == "en":
            english.append(example)
    return english


def make_comparison_side(record: dict) -> dict:
    """Take the few numbers we compare from one answer."""
    cited = cited_articles(record["answer"])
    verified = 0
    for quote in record["quotes"]:
        if quote["verified"]:
            verified += 1
    return {
        "answer": record["answer"],
        "cited": cited,
        # None means that the Code has no answer to this question.
        "right_article": is_hit(record["expected_articles"], cited),
        "answer_words": record["answer_output"]["words"],
        "verified_quotes": verified,
        "seconds": record["elapsed_seconds"],
        "summary_words": record["summary"]["words"],
        "summary_status": record["summary"]["status"],
    }


def make_comparison_row(example: dict, without_summary: dict, with_summary: dict) -> dict:
    return {
        "id": example["id"],
        "question": example["question"],
        "expected_articles": example["expected_articles"],
        "without_summary": make_comparison_side(without_summary),
        "with_summary": make_comparison_side(with_summary),
    }


def average(numbers: list[float]) -> float:
    """The mean with one decimal place, or 0.0 for an empty list."""
    if not numbers:
        return 0.0
    return round(sum(numbers) / len(numbers), 1)


def count_summary_statuses(rows: list[dict]) -> dict:
    """Count the status of the with-summary answers; the other side has no summary."""
    counts = {}
    for row in rows:
        status = row["with_summary"]["summary_status"]
        counts[status] = counts.get(status, 0) + 1
    return counts


def count_comparison_totals(rows: list[dict]) -> dict:
    """Add up both sides for the totals under the table."""
    totals = {
        "questions": len(rows),
        "answerable": 0,
        "right_article": {},
        "summary_status": count_summary_statuses(rows),
        "average_answer_words": {},
        "average_seconds": {},
    }
    for row in rows:
        if row["expected_articles"]:
            totals["answerable"] += 1

    for side in ("without_summary", "with_summary"):
        right_articles = 0
        words = []
        seconds = []
        for row in rows:
            if row[side]["right_article"]:
                right_articles += 1
            words.append(row[side]["answer_words"])
            seconds.append(row[side]["seconds"])
        totals["right_article"][side] = right_articles
        totals["average_answer_words"][side] = average(words)
        totals["average_seconds"][side] = average(seconds)
    return totals


def print_comparison_table(rows: list[dict]) -> None:
    """Print one line per question, with the two answers side by side."""
    print("\nSummary comparison (without summary -> with summary)")
    print(
        f"{'id':<5} {'expected':<10} {'right article':<14} {'answer words':<14} "
        f"{'summary':<16} {'seconds':<14}"
    )
    for row in rows:
        without = row["without_summary"]
        with_summary = row["with_summary"]
        expected = ", ".join(row["expected_articles"]) or "none"
        right_without = hit_text(without["right_article"])
        right_with = hit_text(with_summary["right_article"])
        right_article = f"{right_without} -> {right_with}"
        answer_words = f"{without['answer_words']} -> {with_summary['answer_words']}"
        summary = summary_column(
            {"words": with_summary["summary_words"], "status": with_summary["summary_status"]}
        )
        seconds = f"{without['seconds']} -> {with_summary['seconds']}"
        print(
            f"{row['id']:<5} {expected:<10} {right_article:<14} {answer_words:<14} "
            f"{summary:<16} {seconds:<14}"
        )


def print_comparison_totals(totals: dict) -> None:
    answerable = totals["answerable"]
    right_article = totals["right_article"]
    average_words = totals["average_answer_words"]
    average_seconds = totals["average_seconds"]

    status_parts = []
    for status, count in totals["summary_status"].items():
        status_parts.append(f"{status} {count}")
    status_text = ", ".join(status_parts)

    print()
    print(
        f"Right article cited: {right_article['without_summary']}/{answerable} without, "
        f"{right_article['with_summary']}/{answerable} with the summary"
    )
    print(f"Summary length ({config.SUMMARY_MIN_WORDS}-{config.SUMMARY_MAX_WORDS} words): {status_text}")
    print(
        f"Average answer words: {average_words['without_summary']} without, "
        f"{average_words['with_summary']} with"
    )
    print(
        f"Average time: {average_seconds['without_summary']} s without, "
        f"{average_seconds['with_summary']} s with"
    )


def run_summary_comparison(run_settings: dict) -> Path:
    """Ask every English example question without and then with the summary, and save both."""
    run_id = create_run_id()
    examples = english_examples(read_example_questions())
    metadata, embeddings = run_stage(
        "Load index",
        lambda: load_checked_index(
            run_settings["embedding_model"],
            run_settings["document_language"],
        ),
        run_id,
    )

    # Copies, so the settings the caller gave stay as they were.
    settings_without = dict(run_settings)
    settings_without["use_summary"] = False
    settings_with = dict(run_settings)
    settings_with["use_summary"] = True

    rows = []
    for example in examples:
        write_to_log(f"Summary comparison {example['id']}: {example['question']}", run_id)
        without = ask_question(
            example["question"],
            settings_without,
            metadata,
            embeddings,
            mode="summary-comparison",
            question_id=example["id"],
            expected_articles=example["expected_articles"],
        )
        with_summary = ask_question(
            example["question"],
            settings_with,
            metadata,
            embeddings,
            mode="summary-comparison",
            question_id=example["id"],
            expected_articles=example["expected_articles"],
        )
        rows.append(make_comparison_row(example, without, with_summary))

    totals = count_comparison_totals(rows)
    print_comparison_table(rows)
    print_comparison_totals(totals)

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
        "summary_limits": {
            "min_words": config.SUMMARY_MIN_WORDS,
            "max_words": config.SUMMARY_MAX_WORDS,
        },
        "totals": totals,
        "rows": rows,
    }
    path = save_results("summary_comparison", data)
    print(f"\nAll results are in {path}")
    return path


# --- Retrieval check (search only, no answer model) ---

def make_retrieval_row(example: dict, retrieved: list[dict], queries: list[str]) -> dict:
    articles = unique_articles(retrieved)
    expected = list(dict.fromkeys(example["expected_articles"]))
    relevant_retrieved = [article for article in articles if article in expected]
    reciprocal_rank = None
    precision = None
    recall = None
    if expected:
        for rank, article in enumerate(articles, start=1):
            if article in expected:
                reciprocal_rank = 1.0 / rank
                break
        precision = len(relevant_retrieved) / len(articles) if articles else 0.0
        recall = len(relevant_retrieved) / len(expected)

    return {
        "question_id": example["id"],
        "split": example.get("split", "development"),
        "language": example["language"],
        "topic": example.get("topic", ""),
        "question": example["question"],
        "expected_articles": example["expected_articles"],
        "retrieved_articles": articles,
        "hit_in_top_k": is_hit(example["expected_articles"], articles),
        "precision_at_k": round(precision, 4) if precision is not None else None,
        "recall_at_k": round(recall, 4) if recall is not None else None,
        "reciprocal_rank": round(reciprocal_rank, 4) if reciprocal_rank is not None else None,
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

        precision_values = [row["precision_at_k"] for row in answerable if row["precision_at_k"] is not None]
        recall_values = [row["recall_at_k"] for row in answerable if row["recall_at_k"] is not None]
        reciprocal_ranks = [row["reciprocal_rank"] for row in answerable if row["reciprocal_rank"] is not None]
        totals[language] = {
            "questions": len(language_rows),
            "answerable": len(answerable),
            "hits": hits,
            "not_in_code": len(language_rows) - len(answerable),
            "hit_at_k": round(hits / len(answerable), 4) if answerable else None,
            "precision_at_k": round(sum(precision_values) / len(precision_values), 4) if precision_values else None,
            "recall_at_k": round(sum(recall_values) / len(recall_values), 4) if recall_values else None,
            "mrr_at_k": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4) if reciprocal_ranks else None,
        }

    all_answerable = [row for row in rows if row["expected_articles"]]
    all_hits = sum(bool(row["hit_in_top_k"]) for row in all_answerable)
    all_precision = [row["precision_at_k"] for row in all_answerable if row["precision_at_k"] is not None]
    all_recall = [row["recall_at_k"] for row in all_answerable if row["recall_at_k"] is not None]
    all_rr = [row["reciprocal_rank"] for row in all_answerable if row["reciprocal_rank"] is not None]
    totals["all"] = {
        "questions": len(rows),
        "answerable": len(all_answerable),
        "hits": all_hits,
        "not_in_code": len(rows) - len(all_answerable),
        "hit_at_k": round(all_hits / len(all_answerable), 4) if all_answerable else None,
        "precision_at_k": round(sum(all_precision) / len(all_precision), 4) if all_precision else None,
        "recall_at_k": round(sum(all_recall) / len(all_recall), 4) if all_recall else None,
        "mrr_at_k": round(sum(all_rr) / len(all_rr), 4) if all_rr else None,
    }
    return totals


def print_hit_totals(totals: dict) -> None:
    print(f"\nRetrieval summary (top {config.TOP_K})")
    print(
        f"{'language':<10} {'answerable':<11} {'hit@k':<8} "
        f"{'precision':<10} {'recall':<10} {'MRR':<8}"
    )
    for language, name in LANGUAGE_NAMES.items():
        row = totals[language]
        extra = ""
        if row["not_in_code"]:
            extra = f"  ({row['not_in_code']} not in the Code)"
        hit = f"{row['hits']}/{row['answerable']}" if row["answerable"] else "n/a"
        print(
            f"{name:<10} {row['answerable']:<11} {hit:<8} "
            f"{row['precision_at_k'] if row['precision_at_k'] is not None else 'n/a':<10} "
            f"{row['recall_at_k'] if row['recall_at_k'] is not None else 'n/a':<10} "
            f"{row['mrr_at_k'] if row['mrr_at_k'] is not None else 'n/a':<8}{extra}"
        )


def run_retrieval_check(run_settings: dict) -> Path:
    """Search every example question and count whether the expected article is in the top k."""
    run_id = create_run_id()
    examples = read_example_questions()
    metadata, embeddings = run_stage(
        "Load index",
        lambda: load_checked_index(
            run_settings["embedding_model"],
            run_settings["document_language"],
        ),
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
