from __future__ import annotations
import argparse
from pathlib import Path
import sys
from raglib.ingest import iter_local_documents, read_url, source_record
from raglib.index import get_model, add_documents, search
from raglib.answer import answer_question
from raglib.config import DEFAULT_TOP_K
from raglib.log import write_to_log

def cmd_ingest(args):
    paths = [Path(p) for p in args.paths]
    documents = list(iter_local_documents(paths))
    if not documents:
        write_to_log(f"No supported documents found.")
        return 1
    model = get_model()
    count = add_documents(documents, model)
    write_to_log(f"Ingested {len(documents)} document(s); added {count} new chunk(s).")
    return 0


def cmd_ingest_url(args):
    documents = []
    for url in args.urls:
        write_to_log(f"Fetching {url}")
        text, title = read_url(url)
        if not text.strip():
            write_to_log(f"Warning: no text extracted from {url}")
            continue
        documents.append(source_record(text, title, url))
    if not documents:
        write_to_log(f"No usable web documents found.")
        return 1
    model = get_model()
    count = add_documents(documents, model)
    write_to_log(f"Ingested {len(documents)} URL(s); added {count} new chunk(s).")
    return 0


def cmd_ask(args):
    model = get_model()
    chunks = search(args.question, model, top_k=args.top_k)
    if not chunks:
        write_to_log(f"No relevant evidence found.")
        return 0
    write_to_log(f"=== RETRIEVED EVIDENCE ===")
    for i, c in enumerate(chunks, start=1):
        write_to_log(f"[S{i}] score={c['score']:.3f} | {c.get('document')} | {c.get('article_heading')}")
        write_to_log(f"Source: {c.get('source')}")
        write_to_log(f"{c.get('text', '')[:1200]}")
    write_to_log(f"=== LLM ANSWER ===")
    try:
        write_to_log(f"{answer_question(args.question, chunks)}")
    except requests.ConnectionError:
        write_to_log(f"Could not connect to Ollama. Is it running? Try `ollama serve`.")
        return 2
    except Exception as exc:
        write_to_log(f"Answer generation failed: {exc}")
        return 2
    return 0


def run():
    parser = argparse.ArgumentParser(prog="lt-rag", description="Local bilingual Lithuanian labour-law RAG")
    sub = parser.add_subparsers(required=True)

    ingest = sub.add_parser("ingest", help="Ingest local files or directories")
    ingest.add_argument("paths", nargs="+")
    ingest.set_defaults(func=cmd_ingest)

    ingest_url = sub.add_parser("ingest-url", help="Ingest one or more HTML web URLs")
    ingest_url.add_argument("urls", nargs="+")
    ingest_url.set_defaults(func=cmd_ingest_url)

    ask = sub.add_parser("ask", help="Ask a question against the local index")
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ask.set_defaults(func=cmd_ask)

    args = parser.parse_args()
    global requests
    import requests
    raise SystemExit(args.func(args))