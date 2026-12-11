from __future__ import annotations

import sys
import subprocess
from pathlib import Path
from queue import Empty, Queue
from threading import Thread

from raglib import config
from raglib.command import EXPECTED_ERRORS, run
from raglib.models import (
    answer_model_names,
    check_model_is_installed,
    choose_from_list,
    embedding_model_names,
)
from raglib.ollama_client import list_installed_models
from raglib.pipeline import ensure_document_index


def check_required_models(needs_answer_model: bool = True) -> None:
    """Verify that Ollama is reachable and the configured models are usable."""
    installed = list_installed_models()
    check_model_is_installed(
        config.EMBEDDING_MODEL,
        embedding_model_names(installed),
        "embedding",
    )
    if needs_answer_model:
        check_model_is_installed(
            config.ANSWER_MODEL,
            answer_model_names(installed),
            "answer",
        )


def install_requirements() -> None:
    requirements_file = Path(__file__).with_name("requirements.txt")
    subprocess.check_call([
        sys.executable,
        "-m",
        "pip",
        "install",
        "-r",
        str(requirements_file),
    ])


def show_menu(
    answer_model: str,
    embedding_model: str,
    document_language: str = "lt",
) -> None:
    print()
    print("Lithuanian Labour Code helper")
    print(f"Models: answer {answer_model}, embedding {embedding_model}")
    print(f"Document language: {document_language.upper()}")
    print("1. Choose the models")
    print("2. Build index for the embedding model")
    print("3. Ask a question")
    print("4. Append keyword mappings in batch")
    print("5. Run the example questions")
    print("6. Exit")


def choose_models(answer_model: str, embedding_model: str) -> tuple[str, str]:
    installed = list_installed_models()
    answer_model = choose_from_list(
        "Answer model", answer_model_names(installed), answer_model
    )
    embedding_model = choose_from_list(
        "Embedding model", embedding_model_names(installed), embedding_model
    )
    return answer_model, embedding_model


def ask_in_menu(
    answer_model: str,
    embedding_model: str,
    document_language: str,
) -> None:
    question = input("Type your question: ").strip()
    if not question:
        print("A question is needed.")
        return
    run([
        "ask",
        question,
        "--answer-model",
        answer_model,
        "--embedding-model",
        embedding_model,
        "--document-language",
        document_language,
    ])


def choose_document_language() -> str:
    print("Choose the document language before asking questions:")
    print("1. LT - Lithuanian Labour Code")
    print("2. EN - English Labour Code translation")
    choice = input("Document language (1=LT, 2=EN): ").strip()
    return "en" if choice == "2" else "lt"


def append_mapping_in_menu(answer_model: str) -> None:
    count_text = input("How many keyword inputs: ").strip()
    try:
        count = int(count_text)
    except ValueError:
        print("Please enter a whole number.")
        return
    if count < 1:
        print("At least one keyword input is needed.")
        return

    texts = []
    for index in range(1, count + 1):
        text = input(f"Input {index}: ").strip()
        if not text:
            print(f"Input {index} cannot be empty.")
            return
        texts.append(text)

    run([
        "keyword-mappings",
        *texts,
        "--count",
        str(count),
        "--answer-model",
        answer_model,
    ])


def read_menu_choice(timeout_seconds: int) -> str:
    """Read a menu choice, returning the exit option after inactivity."""
    answers: Queue[str | None] = Queue(maxsize=1)

    def read_input() -> None:
        try:
            answers.put(input("\nChoose an option: ").strip())
        except (EOFError, KeyboardInterrupt):
            answers.put("")

    worker = Thread(target=read_input, daemon=True)
    worker.start()
    try:
        choice = answers.get(timeout=max(0, timeout_seconds))
        return choice if choice is not None else "6"
    except Empty:
        print(f"\nNo option selected within {timeout_seconds} seconds. Exiting.")
        return "6"


def main_process() -> None:
    install_requirements()
    """The menu runs the same commands as the command line, so both behave the same."""
    answer_model = config.ANSWER_MODEL
    embedding_model = config.EMBEDDING_MODEL
    document_language = choose_document_language()
    ensure_document_index(embedding_model, document_language)

    while True:
        show_menu(answer_model, embedding_model, document_language)
        choice = read_menu_choice(config.WAITING_TIME)

        if choice == "6":
            print("Bye.")
            break

        try:
            if choice == "1":
                answer_model, embedding_model = choose_models(answer_model, embedding_model)
            elif choice == "2":
                run([
                    "build-index",
                    "--embedding-model",
                    embedding_model,
                    "--document-language",
                    document_language,
                ])
            elif choice == "3":
                ask_in_menu(answer_model, embedding_model, document_language)
            elif choice == "4":
                append_mapping_in_menu(answer_model)
            elif choice == "5":
                run([
                    "examples",
                    "--answer-model", answer_model,
                    "--embedding-model", embedding_model,
                    "--document-language", document_language,
                ])
            else:
                print("That option does not exist. Type 1, 2, 3, 4, 5 or 6.")
        except EXPECTED_ERRORS as error:
            print(f"Error: {error}")


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv:
        retrieve_only = (
            argv[0] == "ask"
            and (config.RETRIEVE_ONLY or "--retrieve-only" in argv)
        )
    else:
        retrieve_only = config.RETRIEVE_ONLY
    try:
        check_required_models(needs_answer_model=not retrieve_only)
    except EXPECTED_ERRORS as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    if argv:
        return run(argv)
    main_process()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
