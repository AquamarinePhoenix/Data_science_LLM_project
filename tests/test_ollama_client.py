from __future__ import annotations

import numpy as np
import pytest
import requests as real_requests

from raglib import config, ollama_client


class FakeResponse:
    def __init__(self, data=None, ok=True, status_code=200, text=""):
        self.data = data if data is not None else {}
        self.ok = ok
        self.status_code = status_code
        self.text = text

    def json(self):
        return self.data


class FakeRequests:
    """Stands in for the requests module; records every call."""

    RequestException = real_requests.RequestException

    def __init__(self, post_answers=None, get_answer=None, error=None):
        self.post_answers = list(post_answers or [])
        self.get_answer = get_answer
        self.error = error
        self.posts = []
        self.gets = []

    def post(self, url, json=None, timeout=None):
        if self.error:
            raise self.error
        self.posts.append({"url": url, "json": json, "timeout": timeout})
        return self.post_answers.pop(0)

    def get(self, url, timeout=None):
        if self.error:
            raise self.error
        self.gets.append({"url": url, "timeout": timeout})
        return self.get_answer


def install(monkeypatch, fake):
    monkeypatch.setattr(ollama_client, "requests", fake)
    return fake


def test_post_returns_json_from_ollama(monkeypatch):
    fake = install(monkeypatch, FakeRequests([FakeResponse({"ok": 1})]))
    assert ollama_client.post_to_ollama("/api/x", {"a": 1}) == {"ok": 1}
    assert fake.posts[0]["url"] == config.OLLAMA_URL + "/api/x"
    assert fake.posts[0]["json"] == {"a": 1}


def test_post_uses_connect_and_read_timeouts_from_config(monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_CONNECT_TIMEOUT", 7)
    monkeypatch.setattr(config, "OLLAMA_READ_TIMEOUT", 77)
    fake = install(monkeypatch, FakeRequests([FakeResponse({})]))
    ollama_client.post_to_ollama("/api/x", {})
    assert fake.posts[0]["timeout"] == (7, 77)


def test_read_timeout_gives_specific_error(monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_CONNECT_TIMEOUT", 7)
    monkeypatch.setattr(config, "OLLAMA_READ_TIMEOUT", 77)
    install(monkeypatch, FakeRequests(error=real_requests.Timeout("slow")))
    with pytest.raises(RuntimeError, match="timed out.*connect=7s.*read=77s"):
        ollama_client.post_to_ollama("/api/x", {})


def test_post_unreachable_ollama_gives_helpful_error(monkeypatch):
    install(monkeypatch, FakeRequests(error=real_requests.ConnectionError("down")))
    with pytest.raises(RuntimeError, match="Ollama"):
        ollama_client.post_to_ollama("/api/x", {})


def test_post_error_status_raises_with_status_code(monkeypatch):
    bad = FakeResponse(ok=False, status_code=500, text="boom")
    install(monkeypatch, FakeRequests([bad]))
    with pytest.raises(RuntimeError, match="500"):
        ollama_client.post_to_ollama("/api/x", {})


def test_post_error_in_json_raises(monkeypatch):
    install(monkeypatch, FakeRequests([FakeResponse({"error": "model not found"})]))
    with pytest.raises(RuntimeError, match="model not found"):
        ollama_client.post_to_ollama("/api/x", {})


def test_installed_models_list_names_and_capabilities(monkeypatch):
    tags = FakeResponse({"models": [{"name": "gemma4:12b"}, {"name": "bge-m3"}]})
    shows = [
        FakeResponse({"capabilities": ["completion", "vision"]}),
        FakeResponse({"capabilities": ["embedding"]}),
    ]
    fake = install(monkeypatch, FakeRequests(shows, get_answer=tags))

    installed = ollama_client.list_installed_models()

    assert installed == [
        {"name": "gemma4:12b", "capabilities": ["completion", "vision"]},
        {"name": "bge-m3", "capabilities": ["embedding"]},
    ]
    assert fake.gets[0]["url"] == config.OLLAMA_URL + "/api/tags"
    assert fake.posts[0]["url"] == config.OLLAMA_URL + "/api/show"
    assert fake.posts[0]["json"]["model"] == "gemma4:12b"


def test_installed_models_unreachable_ollama_raises(monkeypatch):
    install(monkeypatch, FakeRequests(error=real_requests.ConnectionError("down")))
    with pytest.raises(RuntimeError, match="Ollama"):
        ollama_client.list_installed_models()


def test_qwen3_embedding_uses_instruction():
    assert ollama_client.uses_instruction("qwen3-embedding:0.6b") is True


def test_hf_qwen3_embedding_name_uses_instruction():
    assert ollama_client.uses_instruction("hf.co/Qwen/Qwen3-Embedding-0.6B-GGUF") is True


def test_bge_m3_does_not_use_instruction():
    assert ollama_client.uses_instruction("bge-m3") is False


def test_embed_texts_sends_the_model_it_was_given(monkeypatch):
    fake = install(monkeypatch, FakeRequests([FakeResponse({"embeddings": [[1.0, 0.0]]})]))
    ollama_client.embed_texts(["a"], "bge-m3")
    assert fake.posts[0]["url"].endswith("/api/embed")
    assert fake.posts[0]["json"]["model"] == "bge-m3"


def test_embed_texts_rows_have_length_one(monkeypatch):
    install(monkeypatch, FakeRequests([FakeResponse({"embeddings": [[3.0, 4.0], [0.0, 2.0]]})]))
    matrix = ollama_client.embed_texts(["a", "b"], "bge-m3")
    assert matrix.shape == (2, 2)
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0)


def test_embed_texts_sends_batches_of_configured_size(monkeypatch):
    monkeypatch.setattr(config, "EMBED_BATCH_SIZE", 2)
    answers = [
        FakeResponse({"embeddings": [[1.0, 0.0], [1.0, 0.0]]}),
        FakeResponse({"embeddings": [[0.0, 1.0]]}),
    ]
    fake = install(monkeypatch, FakeRequests(answers))
    matrix = ollama_client.embed_texts(["a", "b", "c"], "bge-m3")
    assert [p["json"]["input"] for p in fake.posts] == [["a", "b"], ["c"]]
    assert matrix.shape == (3, 2)


def test_embed_texts_wrong_count_raises(monkeypatch):
    install(monkeypatch, FakeRequests([FakeResponse({"embeddings": [[1.0, 0.0]]})]))
    with pytest.raises(RuntimeError, match="embeddings"):
        ollama_client.embed_texts(["a", "b"], "bge-m3")


def test_question_for_qwen3_gets_instruction(monkeypatch):
    fake = install(monkeypatch, FakeRequests([FakeResponse({"embeddings": [[1.0, 0.0]]})]))
    ollama_client.embed_question("How long is probation?", "qwen3-embedding:0.6b")
    sent = fake.posts[0]["json"]
    assert sent["model"] == "qwen3-embedding:0.6b"
    assert sent["input"] == [
        f"Instruct: {config.EMBEDDING_INSTRUCTION}\nQuery: How long is probation?"
    ]


def test_question_for_bge_m3_stays_plain(monkeypatch):
    fake = install(monkeypatch, FakeRequests([FakeResponse({"embeddings": [[1.0, 0.0]]})]))
    ollama_client.embed_question("How long is probation?", "bge-m3")
    assert fake.posts[0]["json"]["model"] == "bge-m3"
    assert fake.posts[0]["json"]["input"] == ["How long is probation?"]


def test_embedded_question_is_one_normalised_vector(monkeypatch):
    install(monkeypatch, FakeRequests([FakeResponse({"embeddings": [[3.0, 4.0]]})]))
    vector = ollama_client.embed_question("q", "bge-m3")
    assert vector.shape == (2,)
    assert np.isclose(np.linalg.norm(vector), 1.0)


def test_generate_sends_the_answer_model_it_was_given(monkeypatch):
    fake = install(monkeypatch, FakeRequests([FakeResponse({"response": "hi"})]))
    result = ollama_client.generate("question", "be careful", "llama3:8b")
    sent = fake.posts[0]["json"]
    assert fake.posts[0]["url"].endswith("/api/generate")
    assert result == {"response": "hi"}
    assert sent["model"] == "llama3:8b"
    assert sent["prompt"] == "question"
    assert sent["system"] == "be careful"


def test_generate_sends_no_format_unless_asked(monkeypatch):
    fake = install(monkeypatch, FakeRequests([FakeResponse({})]))
    ollama_client.generate("p", "s", "m")
    assert "format" not in fake.posts[0]["json"]


def test_generate_sends_the_json_schema_as_format(monkeypatch):
    fake = install(monkeypatch, FakeRequests([FakeResponse({})]))
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    ollama_client.generate("p", "s", "m", schema)
    assert fake.posts[0]["json"]["format"] == schema


def test_generate_turns_off_streaming_and_thinking(monkeypatch):
    fake = install(monkeypatch, FakeRequests([FakeResponse({})]))
    ollama_client.generate("p", "s", "m")
    sent = fake.posts[0]["json"]
    assert sent["stream"] is False
    assert sent["think"] is False


def test_generate_passes_options_from_config(monkeypatch):
    fake = install(monkeypatch, FakeRequests([FakeResponse({})]))
    ollama_client.generate("p", "s", "m")
    assert fake.posts[0]["json"]["options"] == {
        "num_ctx": config.NUM_CTX,
        "temperature": config.TEMPERATURE,
        "top_p": config.TOP_P,
        "seed": config.SEED,
        "num_predict": config.NUM_PREDICT,
    }
