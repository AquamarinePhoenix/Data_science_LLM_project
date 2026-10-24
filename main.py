from pathlib import Path
from raglib.chunking import make_chunks
from raglib.log import clear_log, write_to_log
from raglib.command import run as command_run
from raglib.config import DOCS_PATH

def test__():
    doc = {
        "document_id": "doc1",
        "document": "Test law",
        "source": "https://example.test/law",
        "language": "lt",
        "retrieved_at": "2026-01-01T00:00:00+00:00",
        "text": (
            "1 straipsnis. Bendrosios nuostatos\n"
            "Pirmas tekstas.\n\n"
            "2 straipsnis. Kitos nuostatos\n"
            "Antras tekstas."
        ),
    }

    chunks = make_chunks(doc, max_chars=100, overlap=10)

    assert len(chunks) >= 2, "Expected at least two chunks"
    assert all(c["source"] == doc["source"] for c in chunks)
    assert any(c["article_number"] == "1" for c in chunks)
    assert any(c["article_number"] == "2" for c in chunks)

def main():
    clear_log()
    write_to_log("Lithuanian Labour Law RAG")
    write_to_log("1. Ingest documents")
    write_to_log("2. Ask a question")
    write_to_log("3. Exit")

    docs_path = Path(DOCS_PATH)

    while True:
        choice = input("\nChoose an option: ").strip()

        if choice == "1":
            write_to_log(f"Starting ingestion: {docs_path}")
            import sys

            sys.argv = ["lt-rag", "ingest", str(docs_path)]
            command_run()

        elif choice == "2":
            question = input("Enter your question: ").strip()

            if not question:
                write_to_log("Please enter a question.")
                continue

            write_to_log(f"Question: {question}")

            import sys

            sys.argv = ["lt-rag", "ask", question]
            command_run()

        elif choice == "3":
            write_to_log("Goodbye!")
            break

        else:
            write_to_log("Invalid option. Choose 1, 2, or 3.")


if __name__ == "__main__":
    main()
