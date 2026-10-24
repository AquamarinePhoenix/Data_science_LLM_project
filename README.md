# Lithuanian Labour Law RAG

A local-first RAG prototype for searching Lithuanian labour-law documents and answering questions in Lithuanian or English.

## Architecture

1. **Ingestion** — reads PDF, DOCX, TXT, Markdown, and HTML files, or fetches web URLs.
2. **Chunking** — splits documents into passages while preserving source and legal article metadata.
3. **Embeddings** — `BAAI/bge-m3` creates multilingual text embeddings using Sentence Transformers.
4. **Retrieval** — FAISS finds relevant passages using vector similarity.
5. **Generation** — a local Ollama model (`qwen3:4b` by default in the current setup) generates answers from retrieved evidence.
6. **Storage** — document chunks and metadata are stored in JSONL files; vectors are stored in a FAISS index.

## Requirements

- Python 3.11 or newer
- [Ollama](https://ollama.com/) installed and running
- Internet access for initial dependency/model downloads and URL ingestion

## Setup

From the project root, run:

```powershell
python -m pip install -e .
ollama pull qwen3:4b
```

Make sure Ollama is running. Check the installed model with:

```powershell
ollama list
```

The embedding model `BAAI/bge-m3` downloads automatically on first use.

## Usage

Put supported local documents in `docs/`.

**Ingest documents:**

```powershell
python -m raglib.cli ingest .\docs
```

**Ingest a web page:**

```powershell
python -m raglib.cli ingest-url "https://example.lt/legal-act"
```

**Ask a question:**

```powershell
python -m raglib.cli ask "Kokios yra darbuotojo teisės?"
python -m raglib.cli ask "What are the employee's rights?"
```

To use a different Ollama model, set the environment variable in PowerShell:

```powershell
$env:OLLAMA_MODEL = "qwen3:4b"
```

## Project structure

```text
LLM_project/
├── main.py
├── pyproject.toml
├── docs/             # Source documents
├── raglib/
│   ├── cli.py        # Command-line interface
│   ├── ingest.py     # Document loading and extraction
│   ├── chunking.py   # Text chunking and metadata
│   ├── index.py      # Embeddings and FAISS search
│   ├── answer.py     # Ollama answer generation
│   ├── config.py     # Configuration
│   └── log.py        # Logging utilities
└── data/             # Generated index and chunk data
```

## Limitations

This is a prototype, not legal advice. Always verify retrieved passages against the official legal text and check which version was in force on the relevant date. Legal versioning, OCR, and advanced retrieval are not yet fully implemented.
