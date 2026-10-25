"""Small helpers for talking to Ollama.

Ollama runs locally at http://localhost:11434.  We use two endpoints:
  /api/embed     - turn texts into vectors with qwen3-embedding
  /api/generate  - write an answer with gemma4
"""

from __future__ import annotations

import numpy as np
import requests

import config


def _post(path: str, payload: dict, timeout: int | None = None) -> dict:
    """Send one request to Ollama and return the JSON response."""
    url = f"{config.OLLAMA_URL}{path}"
    timeout = timeout or config.REQUEST_TIMEOUT

    try:
        response = requests.post(url, json=payload, timeout=timeout)
    except requests.RequestException as error:
        raise RuntimeError(
            f"Could not reach Ollama at {config.OLLAMA_URL}. "
            "Is Ollama running? Try: ollama list"
        ) from error

    if not response.ok:
        raise RuntimeError(
            f"Ollama returned an error ({response.status_code}): "
            f"{response.text[:300]}"
        )

    data = response.json()
    if data.get("error"):
        raise RuntimeError(f"Ollama error: {data['error']}")

    return data


def _normalise_rows(matrix: np.ndarray) -> np.ndarray:
    """Scale every vector to length 1, so dot product = cosine similarity."""
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(lengths, 1e-12)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed documents (law passages) without a task instruction."""
    vectors: list[list[float]] = []

    for start in range(0, len(texts), config.EMBED_BATCH_SIZE):
        batch = texts[start : start + config.EMBED_BATCH_SIZE]
        data = _post(
            "/api/embed",
            {"model": config.EMBEDDING_MODEL, "input": batch},
        )
        vectors.extend(data["embeddings"])

    if len(vectors) != len(texts):
        raise RuntimeError(
            f"Ollama returned {len(vectors)} embeddings for {len(texts)} texts."
        )

    return _normalise_rows(np.array(vectors, dtype=np.float32))


def embed_query(question: str) -> np.ndarray:
    """Embed a question, with the task instruction Qwen3-Embedding expects."""
    query = f"Instruct: {config.EMBEDDING_INSTRUCTION}\nQuery: {question}"
    data = _post(
        "/api/embed",
        {"model": config.EMBEDDING_MODEL, "input": [query]},
    )
    vector = np.array(data["embeddings"][0], dtype=np.float32)
    return _normalise_rows(vector.reshape(1, -1))[0]


def generate(prompt: str, system: str) -> dict:
    """Ask the answer model and return Ollama's full response dictionary.

    "think": False keeps separate thinking output out of the answer.
    num_ctx is set explicitly because Ollama silently cuts long prompts
    when the context window is too small.
    """
    return _post(
        "/api/generate",
        {
            "model": config.ANSWER_MODEL,
            "prompt": prompt,
            "system": system,
            "stream": False,
            "think": False,
            "options": {
                "num_ctx": config.NUM_CTX,
                "temperature": config.TEMPERATURE,
                "top_p": config.TOP_P,
                "seed": config.SEED,
                "num_predict": config.NUM_PREDICT,
            },
        },
    )
