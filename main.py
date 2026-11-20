from __future__ import annotations

import sys
import subprocess
from pathlib import Path

from raglib import config
from raglib.command import EXPECTED_ERRORS, run
from raglib.models import (
    answer_model_names,
    check_model_is_installed,
    choose_from_list,
    embedding_model_names,
)
from raglib.ollama_client import list_installed_models


def check_required_models() -> None:
    """Verify that Ollama is reachable and the configured models are usable."""
    installed = list_installed_models()
    check_model_is_installed(
        config.EMBEDDING_MODEL,
        embedding_model_names(installed),
        "embedding",
    )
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


def show_menu(answer_model: str, embedding_model: str) -> None:
    print()
    print("Lithuanian Labour Code helper")
    print(f"Models: answer {answer_model}, embedding {embedding_model}")
    print("1. Choose the models")
    print("2. Build index for the embedding model")
    print("3. Ask a question")
    print("4. Run the example questions")
    print("5. Exit")


def choose_models(answer_model: str, embedding_model: str) -> tuple[str, str]:
    installed = list_installed_models()
    answer_model = choose_from_list(
        "Answer model", answer_model_names(installed), answer_model
    )
    embedding_model = choose_from_list(
        "Embedding model", embedding_model_names(installed), embedding_model
    )
    return answer_model, embedding_model


def ask_in_menu(answer_model: str, embedding_model: str) -> None:
    question = input("Type your question: ").strip()
    if not question:
        print("A question is needed.")
        return
    run(["ask", question, "--answer-model", answer_model, "--embedding-model", embedding_model])


def main_process() -> None:
    install_requirements()
    """The menu runs the same commands as the command line, so both behave the same."""
    answer_model = config.ANSWER_MODEL
    embedding_model = config.EMBEDDING_MODEL

    while True:
        show_menu(answer_model, embedding_model)
        choice = input("\nChoose an option: ").strip()

        if choice == "5":
            print("Bye.")
            break

        try:
            if choice == "1":
                answer_model, embedding_model = choose_models(answer_model, embedding_model)
            elif choice == "2":
                run(["build-index", "--embedding-model", embedding_model])
            elif choice == "3":
                ask_in_menu(answer_model, embedding_model)
            elif choice == "4":
                run([
                    "examples",
                    "--answer-model", answer_model,
                    "--embedding-model", embedding_model,
                ])
            else:
                print("That option does not exist. Type 1, 2, 3, 4 or 5.")
        except EXPECTED_ERRORS as error:
            print(f"Error: {error}")


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    try:
        check_required_models()
    except EXPECTED_ERRORS as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    if argv:
        return run(argv)
    main_process()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
