from pathlib import Path
from raglib.log import clear_log, write_to_log
from raglib.config import DOCS_PATH
from raglib.pipeline import answer_user_question, ingest_local_documents, run_pipeline


def show_menu() -> None:
    """Display the available interactive options."""
    write_to_log("Lithuanian Labour Law RAG")
    write_to_log("Options:")
    write_to_log("1. Ingest documents")
    write_to_log("2. Ask a question")
    write_to_log("3. Exit")


def main_process():
    docs_path = Path(DOCS_PATH)

    while True:
        show_menu()
        choice = input("\nChoose an option: ").strip()

        if choice == "1":
            write_to_log(f"Starting ingestion: {docs_path}")
            ingest_local_documents([docs_path])

        elif choice == "2":
            question = input("Enter your question: ").strip()

            if not question:
                write_to_log("Please enter a question.")
                continue

            write_to_log(f"Question: {question}")
            answer_user_question(question)

        elif choice == "3":
            write_to_log("Goodbye!")
            break

        else:
            write_to_log("Invalid option. Choose 1, 2, or 3.")


def main():
    clear_log()
    return run_pipeline(main_process)


if __name__ == "__main__":
    main()
