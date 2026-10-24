from __future__ import annotations
import json
import faiss
from sentence_transformers import SentenceTransformer
from raglib.config import DATA_DIR, EMBEDDING_MODEL, INDEX_PATH, CHUNKS_PATH
from raglib.chunking import make_chunks

class LocalIndex:
    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL)

    def add_documents(self, documents: list[dict]) -> int:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        new_chunks = []
        for document in documents:
            new_chunks.extend(make_chunks(document))
        if not new_chunks:
            return 0

        existing = self.load_chunks(required=False)
        seen = {c["chunk_id"] for c in existing}
        new_chunks = [c for c in new_chunks if c["chunk_id"] not in seen]
        if not new_chunks:
            return 0

        all_chunks = existing + new_chunks
        texts = [c["text"] for c in new_chunks]
        vectors = self.model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True
        ).astype("float32")

        if INDEX_PATH.exists() and existing:
            index = faiss.read_index(str(INDEX_PATH))
            index.add(vectors)
        else:
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)

        faiss.write_index(index, str(INDEX_PATH))
        with CHUNKS_PATH.open("w", encoding="utf-8") as f:
            for chunk in all_chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        return len(new_chunks)

    @staticmethod
    def load_chunks(required: bool = True) -> list[dict]:
        if not CHUNKS_PATH.exists():
            if required:
                raise FileNotFoundError("No index found. Run `lt-rag ingest` first.")
            return []
        with CHUNKS_PATH.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if not INDEX_PATH.exists():
            raise FileNotFoundError("No index found. Run `lt-rag ingest` first.")
        chunks = self.load_chunks()
        index = faiss.read_index(str(INDEX_PATH))
        query_vector = self.model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True
        ).astype("float32")
        scores, ids = index.search(query_vector, min(top_k, len(chunks)))
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            item = dict(chunks[int(idx)])
            item["score"] = float(score)
            results.append(item)
        return results
