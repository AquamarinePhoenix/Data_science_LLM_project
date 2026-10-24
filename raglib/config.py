import os
from pathlib import Path

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
DATA_DIR = Path(os.getenv("RAG_DATA_DIR", "./data"))
INDEX_PATH = DATA_DIR / "faiss.index"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
CHUNK_CHARS = int(os.getenv("RAG_CHUNK_CHARS", "1800"))
CHUNK_OVERLAP_CHARS = int(os.getenv("RAG_CHUNK_OVERLAP_CHARS", "250"))
DEFAULT_TOP_K = int(os.getenv("RAG_TOP_K", "5"))
