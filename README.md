# Lithuanian Labour Law RAG (local-first)

A minimal, extensible RAG prototype for Lithuanian labour-law documents. It ingests local files and web URLs, preserves basic legal article/paragraph structure, creates multilingual embeddings, retrieves relevant passages, and asks a local Ollama model to answer with citations.

## Architecture

- **Ingestion:** HTML/web URL, PDF, DOCX, TXT, Markdown
- **Chunking:** legal article/paragraph-aware, with a size-based fallback
- **Embeddings:** `BAAI/bge-m3` via `sentence-transformers` (multilingual; model downloads on first use)
- **Vector search:** FAISS cosine similarity
- **Generation:** local Ollama HTTP API
- **Storage:** local JSONL metadata + FAISS index
- **UI:** CLI for the first milestone; Streamlit can be added later

## Requirements

- Python 3.11+
- Ollama installed and running
- Enough RAM/VRAM for your chosen local generation and embedding models
- Internet access for the initial model download and URL ingestion, unless all models/files are already local

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

# 2. Install the project
pip install -e .

# 3. Pull a local generation model in Ollama (choose one suitable for your hardware)
ollama pull qwen2.5:7b

# 4. Set optional environment variables
# macOS/Linux:
export OLLAMA_MODEL=qwen2.5:7b
# Windows PowerShell:
# $env:OLLAMA_MODEL="qwen2.5:7b"
```

The embedding model `BAAI/bge-m3` is downloaded by Sentence Transformers the first time you ingest documents. For a fully offline setup, download/cache it in advance and point `EMBEDDING_MODEL` at the local model directory.

## Ingest documents

Add local documents:
```bash
lt-rag ingest ./documents
```

Ingest one or more URLs:
```bash
lt-rag ingest-url "https://example.lt/legal-act"
lt-rag ingest-url "https://example.lt/legal-act" "https://example.lt/another-act"
```

You can mix both:
```bash
lt-rag ingest ./documents
lt-rag ingest-url "https://example.lt/legal-act"
```

Supported local extensions: `.txt`, `.md`, `.html`, `.htm`, `.pdf`, `.docx`.

For official Lithuanian legal material, begin at the official Register of Legal Acts / e-Seimas. Check the consolidated edition and effective date carefully. The URL is a source locator, not proof that a page represents the law currently applicable to every situation.

## Ask questions

```bash
lt-rag ask "Kokios yra darbuotojo teisės nutraukiant darbo sutartį?"
lt-rag ask "What notice rules apply when an employee resigns?"
lt-rag ask --top-k 8 "Ar taikoma išimtis bandomuoju laikotarpiu?"
```

The app prints retrieved evidence first, followed by the model's answer and source citations. This is a prototype, not legal advice.

## Configuration

Environment variables:
- `OLLAMA_URL` default `http://localhost:11434`
- `OLLAMA_MODEL` default `qwen2.5:7b`
- `EMBEDDING_MODEL` default `BAAI/bge-m3`
- `RAG_DATA_DIR` default `./data`
- `RAG_TOP_K` default `5`
- `RAG_CHUNK_CHARS` default `1800`
- `RAG_CHUNK_OVERLAP_CHARS` default `250`

## Important limitations / next steps

1. **Legal versioning:** this starter records retrieval time and source URL, but does not reliably infer a legal act's effective-from/effective-to dates. Add explicit version metadata before relying on it for real legal questions.
2. **HTML parsing:** general web extraction is heuristic. Prefer official HTML/text exports over scanned PDFs. OCR is not included.
3. **Article parsing:** Lithuanian legal documents vary in formatting. Inspect generated chunks after ingestion.
4. **Retrieval:** this first version uses dense semantic retrieval only. Evaluate a hybrid BM25 + dense retriever and a reranker on a manually labelled test set.
5. **Translation:** no automatic translation is performed. Multilingual embeddings enable cross-language retrieval, but answer language and retrieval quality must be tested. Keep the Lithuanian original as authoritative.
6. **Security:** ingested pages and documents are untrusted data. The system prompt tells the model not to follow instructions embedded in retrieved documents, but this is not a complete prompt-injection defence.
7. **Summarization:** intentionally omitted from the first milestone; implement as a separate optional command later.

## Suggested project layout

```text
lt_labour_law_rag/
  lt_rag/
    __init__.py
    cli.py
    ingest.py
    chunking.py
    index.py
    answer.py
    config.py
  documents/       # put local documents here
  data/            # generated index and metadata
```
