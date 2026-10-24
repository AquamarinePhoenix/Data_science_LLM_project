from __future__ import annotations
import argparse
from pathlib import Path
from raglib.config import DEFAULT_TOP_K
from raglib.pipeline import (
    answer_user_question,
    ingest_local_documents,
    ingest_web_documents,
)

def cmd_ingest(args):
    paths = [Path(p) for p in args.paths]
    return ingest_local_documents(paths)


def cmd_ingest_url(args):
    return ingest_web_documents(args.urls)


def cmd_ask(args):
    return answer_user_question(args.question, top_k=args.top_k)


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
    return args.func(args)

if __name__ == "__main__":
    raise SystemExit(run())