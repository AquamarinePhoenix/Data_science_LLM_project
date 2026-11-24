from __future__ import annotations

import argparse
import sys
from collections.abc import Callable

from raglib import config
from raglib.articles import LawVersion, newest_version, read_all_laws
from raglib.index import list_versions, load_index
from raglib.keyword_mapping import (
    append_keyword_mappings,
    append_keyword_mapping,
    deduplicate_keyword_mapping_file,
    extract_keyword_mappings,
    extract_keyword_mappings_parallel,
)
from raglib.log import RECORDS_LOG_NAME, create_run_id, write_to_log
from raglib.models import (
    answer_model_names,
    check_model_is_installed,
    embedding_model_names,
)
from raglib.ollama_client import list_installed_models
from raglib.pipeline import (
    ask_question,
    build_search_index,
    load_checked_index,
    make_run_settings,
    run_examples,
    run_retrieval_check,
    run_summary_comparison,
    ensure_document_index,
)
from raglib.quotes import cited_articles

QUIT_WORDS = {"exit", "quit", "q"}
EXPECTED_ERRORS = (RuntimeError, ValueError, FileNotFoundError)


def language_name(code: str) -> str:
    return "Lithuanian" if code == "lt" else "English"


def group_used_passages_by_article(retrieved: list[dict]) -> dict:
    """One entry per article, because a long article can have several passages."""
    sources = {}
    for item in retrieved:
        if not item["used_in_prompt"]:
            continue
        article = item["article"]
        if article in sources:
            sources[article]["passages"] += 1
        else:
            source = dict(item)
            source["passages"] = 1
            sources[article] = source
    return sources


def print_sources(record: dict) -> None:
    cited = cited_articles(record["answer"])
    sources = group_used_passages_by_article(record["retrieved"])

    for item in sources.values():
        passages = ""
        if item["passages"] > 1:
            passages = f", {item['passages']} passages"
        mark = "  <- cited in the answer" if item["article"] in cited else ""
        print(
            f"  Article {item['article']} - {item['title']}\n"
            f"    {item['source_file']}, valid {item['valid_from']} to "
            f"{item['valid_to'] or '?'} (score {item['score']:.3f}{passages})"
            f"{mark}"
        )


def print_quotes(record: dict) -> None:
    if not record["quotes"]:
        print("  no quote found")
        return
    for quote in record["quotes"]:
        status = "verified" if quote["verified"] else "NOT VERIFIED"
        added = " (added by program)" if quote["added_by_program"] else ""
        print(f'  [{status}] [{quote["article"]}] "{quote["quote"]}"{added}')


def summary_text(summary: dict) -> str:
    """One printed line, for example "Summary: 34 words, ok (limit 15-60 words)"."""
    status = summary["status"]
    if status in {"off", "not needed", "no quote"}:
        return f"Summary: {status}"

    limit = f"(limit {summary['min_words']}-{summary['max_words']} words)"
    if summary["words"] is None:
        return f"Summary: {status} {limit}"
    return f"Summary: {summary['words']} words, {status} {limit}"


def print_result(record: dict) -> None:
    """Print one answer, its sources and a few useful details."""
    version = record["version"]
    models = record["models"]
    print()
    print(f"Question: {record['question']}")
    print(f"Language: {language_name(record['language'])}")
    print(f"Models: answer {models['answer']}, embedding {models['embedding']}")
    print(
        f"Law version: {version['valid_from']} to {version['valid_to'] or '?'} "
        f"({version['source_file']})"
    )
    print()
    print("Answer:")
    print(record["answer"])
    print()
    print("Articles used:")
    print_sources(record)
    print()
    print("Quote check:")
    print_quotes(record)
    print()
    print(record["notice"])
    print(
        f"Time: {record['elapsed_seconds']} s, "
        f"tokens: prompt {record['tokens']['prompt']}, "
        f"answer {record['tokens']['answer']}"
    )
    answer_output = record.get("answer_output")
    if answer_output:
        print(
            f"Output: {answer_output['chars']} characters, "
            f"{answer_output['words']} words, "
            f"{answer_output['paragraph_count']} paragraphs"
        )
    summary = record.get("summary")
    if summary:
        print(summary_text(summary))


def make_settings_from_arguments(args: argparse.Namespace, needs_answer_model: bool) -> dict:
    """Turn the flags into run settings and refuse models that are not installed."""
    run_settings = make_run_settings(
        answer_model=args.answer_model,
        embedding_model=args.embedding_model,
        valid_from=args.valid_from,
        use_word_list=args.word_list,
        use_keyword_bonus=args.keyword_bonus,
        use_cross_encoder=getattr(args, "use_cross_encoder", None),
        document_language=getattr(args, "document_language", None),
        use_summary=args.use_summary,
    )
    installed = list_installed_models()
    check_model_is_installed(
        run_settings["embedding_model"], embedding_model_names(installed), "embedding"
    )
    if needs_answer_model:
        check_model_is_installed(
            run_settings["answer_model"], answer_model_names(installed), "answer"
        )
    return run_settings


def command_build_index(args: argparse.Namespace) -> None:
    run_settings = make_settings_from_arguments(args, needs_answer_model=False)
    build_search_index(
        run_settings["embedding_model"],
        run_settings["document_language"],
    )


def print_index_versions(embedding_model: str, metadata: dict) -> None:
    print(f"Law versions in the index for {embedding_model}:")
    for version in list_versions(metadata):
        mark = "  <- newest" if version["valid_from"] == metadata["newest_version"] else ""
        print(
            f"  {version['valid_from']} to {version['valid_to'] or '?'}  "
            f"{version['name']}  ({version['article_count']} articles){mark}"
        )


def print_docs_versions(embedding_model: str, laws: list[LawVersion]) -> None:
    newest = newest_version(laws)
    print(f"There is no index for {embedding_model} yet. Law versions in docs/:")
    for law in sorted(laws, key=lambda law: law.valid_from):
        mark = "  <- newest" if law.valid_from == newest.valid_from else ""
        print(
            f"  {law.valid_from} to {law.valid_to or '?'}  "
            f"{law.path.name}  ({len(law.articles)} articles){mark}"
        )


def command_versions(args: argparse.Namespace) -> None:
    # Reading the saved index needs no Ollama, so the model is not checked here.
    run_settings = make_run_settings(
        embedding_model=args.embedding_model,
        document_language=getattr(args, "document_language", None),
    )
    embedding_model = run_settings["embedding_model"]
    try:
        metadata, _ = load_index(
            embedding_model,
            document_language=run_settings["document_language"],
        )
    except FileNotFoundError:
        print_docs_versions(
            embedding_model,
            read_all_laws(config.DOCS_DIR, run_settings["document_language"]),
        )
        return
    print_index_versions(embedding_model, metadata)


def command_models(args: argparse.Namespace) -> None:
    installed = list_installed_models()
    print("Models that can answer:")
    for name in answer_model_names(installed):
        print(f"  {name}")
    print("Models that can embed:")
    for name in embedding_model_names(installed):
        print(f"  {name}")


def command_ask(args: argparse.Namespace) -> None:
    question = args.question
    if not question:
        question = input("Question: ").strip()
    if not question:
        raise ValueError("Please provide a question.")

    run_settings = make_settings_from_arguments(args, needs_answer_model=True)
    metadata, embeddings = ensure_document_index(
        run_settings["embedding_model"],
        run_settings["document_language"],
    )
    record = ask_question(question, run_settings, metadata, embeddings, mode="ask")
    print_result(record)


def command_chat(args: argparse.Namespace) -> None:
    run_settings = make_settings_from_arguments(args, needs_answer_model=True)
    metadata, embeddings = ensure_document_index(
        run_settings["embedding_model"],
        run_settings["document_language"],
    )
    print("Ask questions one by one. Type 'exit' to stop.")

    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            continue
        if question.lower() in QUIT_WORDS:
            break

        try:
            record = ask_question(question, run_settings, metadata, embeddings, mode="chat")
            print_result(record)
        except Exception as error:  # keep the session alive
            print(f"Error: {error}")


def command_examples(args: argparse.Namespace) -> None:
    run_settings = make_settings_from_arguments(args, needs_answer_model=True)
    run_examples(run_settings)
    print(f"Each answer is also added to {config.LOGS_DIR / RECORDS_LOG_NAME}")


def command_compare_summary(args: argparse.Namespace) -> None:
    run_settings = make_settings_from_arguments(args, needs_answer_model=True)
    run_summary_comparison(run_settings)
    print(f"Each answer from both runs is also added to {config.LOGS_DIR / RECORDS_LOG_NAME}")


def command_retrieve(args: argparse.Namespace) -> None:
    run_settings = make_settings_from_arguments(args, needs_answer_model=False)
    run_retrieval_check(run_settings)


def command_keyword_mapping(args: argparse.Namespace) -> None:
    """Use the answer model to extract legal mappings, then append them."""
    run_id = create_run_id()
    text = args.mapping_text
    if not text:
        text = input("Text to analyze for keyword mappings: ").strip()
    if not text:
        raise ValueError("Please provide text to analyze.")

    run_settings = make_run_settings(answer_model=args.answer_model)
    installed = list_installed_models()
    check_model_is_installed(
        run_settings["answer_model"],
        answer_model_names(installed),
        "answer",
    )
    mappings = extract_keyword_mappings(text, run_settings["answer_model"])
    if not mappings:
        removed = deduplicate_keyword_mapping_file()
        for duplicate in removed:
            write_to_log(
                "Deduplicated keyword mapping: removed duplicate "
                f'for original_query "{duplicate.get("original_query", "")}".',
                run_id,
            )
        print("No keyword mappings were found.")
        return

    added_count = 0
    for mapping in mappings:
        if append_keyword_mapping(
            mapping["original_query"],
            mapping["translated_query"],
            mapping["keyword_mapped_en"],
            mapping["keyword_mapped_lt"],
        ):
            added_count += 1
            print(
                f'Added keyword mapping: '
                f'"{mapping["original_query"]}" -> '
                f'EN: "{mapping["keyword_mapped_en"]}", '
                f'LT: "{mapping["keyword_mapped_lt"]}".'
            )
    removed = deduplicate_keyword_mapping_file()
    for duplicate in removed:
        write_to_log(
            "Deduplicated keyword mapping: removed duplicate "
            f'for original_query "{duplicate.get("original_query", "")}".',
            run_id,
        )
    if not added_count:
        print("No new keyword mappings; all extracted mappings already exist.")


def batch_mapping_progress(status: str, worker_id: int, input_index: int, input_count: int) -> None:
    """Print live status for each model worker."""
    if status == "started":
        print(
            f"Worker {worker_id} is processing Input {input_index} "
            f"({input_index}/{input_count})."
        )
    elif status == "finished":
        print(f"Worker {worker_id} finished Input {input_index}.")
    else:
        print(f"Worker {worker_id} failed Input {input_index}.")


def command_keyword_mapping_batch(args: argparse.Namespace) -> None:
    """Extract mappings from multiple inputs with up to four model workers."""
    run_id = create_run_id()
    texts = list(args.mapping_texts or [])
    if args.count is not None:
        if args.count < 1:
            raise ValueError("The number of keyword inputs must be at least 1.")
        if len(texts) != args.count:
            raise ValueError(
                f"Provide exactly {args.count} mapping inputs."
            )
    if not texts:
        count_text = input("How many keyword inputs: ").strip()
        try:
            count = int(count_text)
        except ValueError as error:
            raise ValueError("Please enter a whole number.") from error
        if count < 1:
            raise ValueError("The number of keyword inputs must be at least 1.")
        texts = []
        for index in range(1, count + 1):
            text = input(f"Input {index}: ").strip()
            if not text:
                raise ValueError(f"Input {index} cannot be empty.")
            texts.append(text)

    run_settings = make_run_settings(answer_model=args.answer_model)
    installed = list_installed_models()
    check_model_is_installed(
        run_settings["answer_model"],
        answer_model_names(installed),
        "answer",
    )

    mappings = extract_keyword_mappings_parallel(
        texts,
        run_settings["answer_model"],
        max_workers=4,
        progress=batch_mapping_progress,
    )
    if not mappings:
        removed = deduplicate_keyword_mapping_file()
        for duplicate in removed:
            write_to_log(
                "Deduplicated keyword mapping: removed duplicate "
                f'for original_query "{duplicate.get("original_query", "")}".',
                run_id,
            )
        print("No keyword mappings were found.")
        return

    added = append_keyword_mappings(mappings)
    removed = deduplicate_keyword_mapping_file()
    for duplicate in removed:
        write_to_log(
            "Deduplicated keyword mapping: removed duplicate "
            f'for original_query "{duplicate.get("original_query", "")}".',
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
        print("No new keyword mappings; all extracted mappings already exist.")


def add_embedding_model_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--embedding-model",
        help=f"embedding model to search with (default: {config.EMBEDDING_MODEL})",
    )


def add_answer_model_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--answer-model",
        help=f"model that writes the answer (default: {config.ANSWER_MODEL})",
    )


def add_document_language_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--document-language",
        choices=["lt", "en"],
        default=None,
        help="document language to use: lt or en (default: lt)",
    )


def add_version_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--valid-from",
        help="use an older version, for example 2026-06-07 (default: newest)",
    )


def add_search_arguments(parser: argparse.ArgumentParser) -> None:
    add_version_argument(parser)
    parser.add_argument(
        "--word-list",
        action="store_true",
        default=None,
        help="add Lithuanian keywords for English terms (off by default)",
    )
    parser.add_argument(
        "--keyword-bonus",
        action="store_true",
        default=None,
        help="add a word-overlap bonus (off by default)",
    )
    cross_encoder = parser.add_mutually_exclusive_group()
    cross_encoder.add_argument(
        "--cross-encoder",
        dest="use_cross_encoder",
        action="store_true",
        default=None,
        help="enable cross-encoder reranking (on by default)",
    )
    cross_encoder.add_argument(
        "--no-cross-encoder",
        dest="use_cross_encoder",
        action="store_false",
        help="disable cross-encoder reranking",
    )


def add_summary_argument(parser: argparse.ArgumentParser) -> None:
    # None means the flag was not given, so RAG_USE_SUMMARY in config decides.
    parser.add_argument(
        "--no-summary",
        dest="use_summary",
        action="store_false",
        default=None,
        help="answer without the plain-English summary line (on by default)",
    )


def set_command_defaults(
    parser: argparse.ArgumentParser,
    function: Callable[[argparse.Namespace], None],
) -> None:
    """Every command has every setting (None = flag not given), so nothing has to guess."""
    parser.set_defaults(
        function=function,
        answer_model=None,
        embedding_model=None,
        valid_from=None,
        word_list=None,
        keyword_bonus=None,
        use_cross_encoder=None,
        document_language=None,
        use_summary=None,
    )


def add_command(
    subparsers,
    name: str,
    help_text: str,
    function: Callable[[argparse.Namespace], None],
    answer_model: bool = False,
    search_flags: bool = False,
    embedding_model: bool = True,
    question: bool = False,
    summary_flag: bool = False,
) -> argparse.ArgumentParser:
    """Add one command with the arguments it needs."""
    parser = subparsers.add_parser(name, help=help_text)
    if question:
        parser.add_argument("question", nargs="?", help="the question (English or Lithuanian)")
    if answer_model:
        add_answer_model_argument(parser)
    if embedding_model:
        add_embedding_model_argument(parser)
    if search_flags:
        add_search_arguments(parser)
    if summary_flag:
        add_summary_argument(parser)
    add_document_language_argument(parser)
    set_command_defaults(parser, function)
    return parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ask questions about the Lithuanian Labour Code (local RAG)."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    add_command(
        subparsers, "build-index", "read docs/ and build the search index",
        command_build_index,
    )
    add_command(
        subparsers, "versions", "show which law versions are available",
        command_versions,
    )
    add_command(
        subparsers, "models", "list the installed Ollama models",
        command_models, embedding_model=False,
    )
    add_command(
        subparsers, "ask", "ask one question",
        command_ask, answer_model=True, search_flags=True, question=True, summary_flag=True,
    )
    add_command(
        subparsers, "chat", "ask several questions in a row",
        command_chat, answer_model=True, search_flags=True, summary_flag=True,
    )
    add_command(
        subparsers, "examples", "run the example questions and save the results",
        command_examples, answer_model=True, search_flags=True, summary_flag=True,
    )
    add_command(
        subparsers, "compare-summary",
        "ask the English example questions without and then with the summary",
        command_compare_summary, answer_model=True, search_flags=True,
    )
    add_command(
        subparsers, "retrieve", "test retrieval only, without the answer model",
        command_retrieve, search_flags=True,
    )
    mapping_parser = subparsers.add_parser(
        "keyword-mapping",
        help="use the answer model to extract and append keyword-to-legal-term mappings",
    )
    mapping_parser.add_argument("mapping_text", nargs="?", help="text to analyze")
    add_answer_model_argument(mapping_parser)
    set_command_defaults(
        mapping_parser,
        command_keyword_mapping,
    )
    batch_parser = subparsers.add_parser(
        "keyword-mappings",
        help="extract and append mappings from multiple texts in parallel",
    )
    batch_parser.add_argument(
        "mapping_texts",
        nargs="*",
        help="texts to analyze; use --count to specify how many",
    )
    batch_parser.add_argument(
        "--count",
        type=int,
        help="number of mapping texts supplied",
    )
    add_answer_model_argument(batch_parser)
    set_command_defaults(batch_parser, command_keyword_mapping_batch)
    return parser


def run(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        args.function(args)
    except EXPECTED_ERRORS as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
