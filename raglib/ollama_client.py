from __future__ import annotations

import numpy as np
import requests

from raglib import config

MIN_VECTOR_LENGTH = 1e-12
UNREACHABLE_MESSAGE = "Could not reach Ollama at {url}. Is Ollama running? Try: ollama list"
REQUEST_TIMEOUT = requests.Timeout
REQUEST_EXCEPTION = requests.RequestException


def read_ollama_response(response: requests.Response) -> dict:
    if not response.ok:
        raise RuntimeError(
            f"Ollama returned an error ({response.status_code}): {response.text[:300]}"
        )

    data = response.json()
    if data.get("error"):
        raise RuntimeError(f"Ollama error: {data['error']}")
    return data


def call_ollama(method: str, path: str, payload: dict | None = None) -> dict:
    url = f"{config.OLLAMA_URL}{path}"
    timeout = (config.OLLAMA_CONNECT_TIMEOUT, config.OLLAMA_READ_TIMEOUT)
    try:
        if method == "post":
            response = requests.post(url, json=payload, timeout=timeout)
        else:
            response = requests.get(url, timeout=timeout)
    except REQUEST_TIMEOUT as error:
        raise RuntimeError(
            f"Ollama request timed out: connect={config.OLLAMA_CONNECT_TIMEOUT}s, "
            f"read={config.OLLAMA_READ_TIMEOUT}s"
        ) from error
    except REQUEST_EXCEPTION as error:
        raise RuntimeError(UNREACHABLE_MESSAGE.format(url=config.OLLAMA_URL)) from error
    return read_ollama_response(response)


def post_to_ollama(path: str, payload: dict) -> dict:
    return call_ollama("post", path, payload)


def get_from_ollama(path: str) -> dict:
    return call_ollama("get", path)


def list_installed_models() -> list[dict]:
    tags = get_from_ollama("/api/tags")

    installed = []
    for model in tags.get("models", []):
        details = post_to_ollama("/api/show", {"model": model["name"]})
        installed.append({"name": model["name"], "capabilities": details.get("capabilities", [])})
    return installed


def uses_instruction(embedding_model: str) -> bool:
    lower_name = embedding_model.lower()
    for instruction_model in config.INSTRUCTION_MODELS:
        if instruction_model in lower_name:
            return True
    return False


def normalise_rows(matrix: np.ndarray) -> np.ndarray:
    """Make every vector length 1, so a dot product is the cosine similarity."""
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(lengths, MIN_VECTOR_LENGTH)


def embed_texts(texts: list[str], embedding_model: str) -> np.ndarray:
    vectors = []
    for start in range(0, len(texts), config.EMBED_BATCH_SIZE):
        batch = texts[start : start + config.EMBED_BATCH_SIZE]
        data = post_to_ollama("/api/embed", {"model": embedding_model, "input": batch})
        vectors.extend(data["embeddings"])

    if len(vectors) != len(texts):
        raise RuntimeError(f"Ollama returned {len(vectors)} embeddings for {len(texts)} texts.")

    return normalise_rows(np.array(vectors, dtype=np.float32))


def embed_question(question: str, embedding_model: str) -> np.ndarray:
    text = question
    if uses_instruction(embedding_model):
        text = f"Instruct: {config.EMBEDDING_INSTRUCTION}\nQuery: {question}"

    data = post_to_ollama("/api/embed", {"model": embedding_model, "input": [text]})
    vector = np.array(data["embeddings"][0], dtype=np.float32)
    return normalise_rows(vector.reshape(1, -1))[0]


def generate(
    prompt: str,
    system: str,
    answer_model: str,
    output_format: dict | None = None,
) -> dict:
    """Ask the answer model. With output_format (a JSON schema) Ollama only lets
    the model write JSON that fits the schema."""
    # num_ctx is set explicitly because Ollama silently cuts a prompt that does not fit.
    payload = {
        "model": answer_model,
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
    }
    if output_format is not None:
        payload["format"] = output_format
    return post_to_ollama("/api/generate", payload)
