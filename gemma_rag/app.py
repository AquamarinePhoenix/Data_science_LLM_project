"""Command-line interface for the Lithuanian Labour Code question-answering prototype.

Examples:
    python app.py build-index
    python app.py versions
    python app.py ask "How long is paternity leave for a father?"
    python app.py ask "Koks yra maksimalus išbandymo terminas?"
    python app.py chat
    python app.py examples
    python app.py retrieve
    python app.py retrieve --word-list --keyword-bonus
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime

import config
from indexer import build_index, list_versions, load_index
from law import read_all_laws
from qa import Assistant


def language_name(code: str) -> str:
    return "Lithuanian" if code == "lt" else "English"


def print_result(record: dict) -> None:
    """Print one answer, its sources and a few useful details."""
    version = record["version"]
    print()
    print(f"Question: {record['question']}")
    print(f"Language: {language_name(record['language'])}")
    print(
        f"Version used: {version['valid_from']} to {version['valid_to'] or '?'} "
        f"({version['source_file']})"
    )
    print()
    print("Answer:")
    print(record["answer"])
    print()
    print("Sources:")
    cited = set(re.findall(r"\[(\d{1,3}(?:¹)?)\]", record["answer"]))

    # One line per article.  A long article may have several passages.
    sources: dict[str, dict] = {}
    for item in record["retrieved"]:
        if not item["used_in_prompt"]:
            continue
        if item["article"] not in sources:
            sources[item["article"]] = {**item, "passages": 1}
        else:
            sources[item["article"]]["passages"] += 1

    for item in sources.values():
        passages = (
            f", {item['passages']} passages" if item["passages"] > 1 else ""
        )
        mark = "  <- cited in the answer" if item["article"] in cited else ""
        print(
            f"  Article {item['article']} - {item['title']}\n"
            f"    {item['source_file']}, valid {item['valid_from']} to "
            f"{item['valid_to'] or '?'} (score {item['score']:.3f}{passages})"
            f"{mark}"
        )

    print()
    print("Quotes (checked against the retrieved law text):")
    if record["quotes"]:
        for quote in record["quotes"]:
            status = "verified" if quote["verified"] else "NOT VERIFIED"
            added = " (added by program)" if quote["added_by_program"] else ""
            print(f'  [{status}] [{quote["article"]}] "{quote["quote"]}"{added}')
    else:
        print("  no quote")

    print()
    print(record["notice"])
    print(
        f"Time: {record['elapsed_seconds']} s | "
        f"tokens: prompt {record['tokens']['prompt']}, "
        f"answer {record['tokens']['answer']}"
    )


def command_build_index(args: argparse.Namespace) -> None:
    build_index()


def command_versions(args: argparse.Namespace) -> None:
    try:
        metadata, _ = load_index()
        versions = list_versions(metadata)
        newest = metadata["newest_version"]
        print("Versions in the index:")
        for version in versions:
            mark = "  <- newest" if version["valid_from"] == newest else ""
            print(
                f"  {version['valid_from']} to {version['valid_to'] or '?'}  "
                f"{version['name']}  ({version['article_count']} articles)"
                f"{mark}"
            )
    except FileNotFoundError:
        laws = read_all_laws(config.DOCUMENTS_DIR)
        newest = max(law.valid_from for law in laws)
        print("No index yet. Versions in documents/:")
        for law in sorted(laws, key=lambda item: item.valid_from):
            mark = "  <- newest" if law.valid_from == newest else ""
            print(
                f"  {law.valid_from} to {law.valid_to or '?'}  "
                f"{law.path.name}  ({len(law.articles)} articles){mark}"
            )


def command_ask(args: argparse.Namespace) -> None:
    question = args.question
    if not question:
        question = input("Question: ").strip()
    if not question:
        raise ValueError("Please provide a question.")

    assistant = Assistant(
        valid_from=args.valid_from,
        use_word_list=args.word_list,
        use_keyword_bonus=args.keyword_bonus,
    )
    record = assistant.ask(question, mode="ask")
    print_result(record)


def command_chat(args: argparse.Namespace) -> None:
    assistant = Assistant(
        valid_from=args.valid_from,
        use_word_list=args.word_list,
        use_keyword_bonus=args.keyword_bonus,
    )
    print("Interactive mode. Type a question, or 'exit' to stop.")

    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break

        try:
            record = assistant.ask(question, mode="chat")
            print_result(record)
        except Exception as error:      # keep the session alive
            print(f"Error: {error}")


def _unique_articles(retrieved: list[dict]) -> list[str]:
    """Unique article numbers in retrieval order."""
    numbers = []
    for item in retrieved:
        if item["article"] not in numbers:
            numbers.append(item["article"])
    return numbers


def _retrieved_articles(record: dict) -> list[str]:
    """Unique article numbers in retrieval order."""
    return _unique_articles(record["retrieved"])


def command_retrieve(args: argparse.Namespace) -> None:
    """Run retrieval only on the example questions (no answer model)."""
    with open(config.EXAMPLES_FILE, encoding="utf-8") as file:
        questions = json.load(file)

    assistant = Assistant(
        valid_from=args.valid_from,
        use_word_list=args.word_list,
        use_keyword_bonus=args.keyword_bonus,
    )
    results = []

    print("Retrieval only (no answer model).")
    print(f"Settings: {assistant.search_settings}")

    for item in questions:
        version, retrieved, queries = assistant.retrieve(item["question"])
        articles = _unique_articles(retrieved)
        expected = item["expected_articles"]

        if expected:
            hit = bool(set(expected) & set(articles))
            hit_text = "yes" if hit else "no"
        else:
            hit = None
            hit_text = "n/a"

        result = {
            "question_id": item["id"],
            "split": item.get("split", "development"),
            "language": item["language"],
            "topic": item.get("topic", ""),
            "question": item["question"],
            "expected_articles": expected,
            "retrieved_articles": articles,
            "hit_top_5": hit,
            "queries": queries,
            "version": {
                "valid_from": version["valid_from"],
                "valid_to": version["valid_to"],
                "source_file": version["name"],
            },
            "retrieved": retrieved,
        }
        results.append(result)

        expected_text = ", ".join(expected) or "none"
        print(
            f"[{item['id']}] {item['language']} expected {expected_text:<6} "
            f"| top 5: {', '.join(articles):<24} | hit: {hit_text}"
        )

    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = config.LOGS_DIR / f"retrieval_{stamp}.json"
    output = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "settings": assistant.search_settings,
        "version": results[0]["version"] if results else None,
        "totals": _retrieval_totals(results),
        "results": results,
    }
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)

    _print_retrieval_totals(results)
    print(f"\nSaved retrieval results to {output_path}")


def _retrieval_totals(results: list[dict]) -> dict:
    """Count hits for English and Lithuanian separately."""
    totals = {}
    for language in ("en", "lt"):
        rows = [row for row in results if row["language"] == language]
        answerable = [row for row in rows if row["expected_articles"]]
        hits = sum(1 for row in answerable if row["hit_top_5"])
        totals[language] = {
            "questions": len(rows),
            "answerable": len(answerable),
            "hits": hits,
            "not_in_code": len(rows) - len(answerable),
        }
    return totals


def _print_retrieval_totals(results: list[dict]) -> None:
    totals = _retrieval_totals(results)
    print("\nSummary (expected article in the top 5)")
    print(f"{'language':<10} {'questions':<10} {'answerable':<11} {'hits':<10}")
    for language, name in (("en", "English"), ("lt", "Lithuanian")):
        row = totals[language]
        extra = (
            f"  ({row['not_in_code']} not in the Code)"
            if row["not_in_code"]
            else ""
        )
        print(
            f"{name:<10} {row['questions']:<10} {row['answerable']:<11} "
            f"{row['hits']}/{row['answerable']}{extra}"
        )


def command_examples(args: argparse.Namespace) -> None:
    with open(config.EXAMPLES_FILE, encoding="utf-8") as file:
        questions = json.load(file)

    assistant = Assistant(
        valid_from=args.valid_from,
        use_word_list=args.word_list,
        use_keyword_bonus=args.keyword_bonus,
    )
    results = []

    for item in questions:
        print(f"\n[{item['id']}] {item['question']}")
        record = assistant.ask(
            item["question"],
            mode="examples",
            question_id=item["id"],
            expected_articles=item["expected_articles"],
        )
        results.append(record)
        print_result(record)

    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = config.LOGS_DIR / f"examples_{stamp}.json"
    output = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "models": {
            "answer": config.ANSWER_MODEL,
            "embedding": config.EMBEDDING_MODEL,
        },
        "settings": assistant.search_settings,
        "seed": config.SEED,
        "results": results,
    }
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)

    print("\nSummary")
    print(f"{'id':<5} {'lang':<5} {'expected':<12} {'retrieved':<24} {'hit':<5}")
    for record in results:
        expected = ", ".join(record["expected_articles"] or []) or "none"
        retrieved = ", ".join(_retrieved_articles(record)) or "none"
        hit = (
            "yes"
            if record["expected_articles"]
            and set(record["expected_articles"]) & set(_retrieved_articles(record))
            else "no"
        )
        if not record["expected_articles"]:
            hit = "n/a"
        print(
            f"{record['question_id']:<5} {record['language']:<5} "
            f"{expected:<12} {retrieved:<24} {hit:<5}"
        )

    print(f"\nSaved all results to {output_path}")
    print(f"Every question is also appended to {config.LOGS_DIR / 'qa_log.jsonl'}")


def _add_version_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--valid-from",
        help="use an older version, for example 2026-06-07 (default: newest)",
    )


def _add_search_arguments(parser: argparse.ArgumentParser) -> None:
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ask questions about the Lithuanian Labour Code (local RAG)."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser(
        "build-index", help="read documents/ and build the search index"
    )
    build.set_defaults(function=command_build_index)

    versions = subparsers.add_parser(
        "versions", help="show which law versions are available"
    )
    versions.set_defaults(function=command_versions)

    ask = subparsers.add_parser("ask", help="ask one question")
    ask.add_argument("question", nargs="?", help="the question (English or Lithuanian)")
    _add_version_argument(ask)
    _add_search_arguments(ask)
    ask.set_defaults(function=command_ask)

    chat = subparsers.add_parser("chat", help="ask several questions in a row")
    _add_version_argument(chat)
    _add_search_arguments(chat)
    chat.set_defaults(function=command_chat)

    examples = subparsers.add_parser(
        "examples", help="run the example questions and save the results"
    )
    _add_version_argument(examples)
    _add_search_arguments(examples)
    examples.set_defaults(function=command_examples)

    retrieve = subparsers.add_parser(
        "retrieve", help="test retrieval only, without the answer model"
    )
    _add_version_argument(retrieve)
    _add_search_arguments(retrieve)
    retrieve.set_defaults(function=command_retrieve)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        args.function(args)
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
