from __future__ import annotations
import argparse
from pathlib import Path
import sys
from raglib.ingest import iter_local_documents, read_url, source_record
from raglib.index import LocalIndex
from raglib.answer import answer_question
from raglib.config import DEFAULT_TOP_K

def cmd_ingest(args):
    paths = [Path(p) for p in args.paths]
    documents = list(iter_local_documents(paths))
    if not documents:
        print("No supported documents found.", file=sys.stderr)
        return 1
    index = LocalIndex()
    count = index.add_documents(documents)
    print(f"Ingested {len(documents)} document(s); added {count} new chunk(s).")
    return 0


def cmd_ingest_url(args):
    documents = []
    for url in args.urls:
        print(f"Fetching {url}")
        text, title = read_url(url)
        if not text.strip():
            print(f"Warning: no text extracted from {url}", file=sys.stderr)
            continue
        documents.append(source_record(text, title, url))
    if not documents:
        print("No usable web documents found.", file=sys.stderr)
        return 1
    count = LocalIndex().add_documents(documents)
    print(f"Ingested {len(documents)} URL(s); added {count} new chunk(s).")
    return 0


def cmd_ask(args):
    index = LocalIndex()
    chunks = index.search(args.question, top_k=args.top_k)
    if not chunks:
        print("No relevant evidence found.")
        return 0
    print("\n=== RETRIEVED EVIDENCE ===\n")
    for i, c in enumerate(chunks, start=1):
        print(f"[S{i}] score={c['score']:.3f} | {c.get('document')} | {c.get('article_heading')}")
        print(f"Source: {c.get('source')}")
        print(c.get("text", "")[:1200])
        print()
    print("\n=== LLM ANSWER ===\n")
    try:
        print(answer_question(args.question, chunks))
    except requests.ConnectionError:
        print("Could not connect to Ollama. Is it running? Try `ollama serve`.", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Answer generation failed: {exc}", file=sys.stderr)
        return 2
    return 0


def main():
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


if __name__ == "__main__":
    main()
