from __future__ import annotations

import importlib

import pytest

from raglib import config

ENV_NAMES = [
    "ANSWER_MODEL", "OLLAMA_MODEL", "EMBEDDING_MODEL", "OLLAMA_TIMEOUT",
    "OLLAMA_CONNECT_TIMEOUT", "OLLAMA_READ_TIMEOUT",
    "RAG_TOP_K", "OLLAMA_TEMPERATURE", "RAG_WAITING_TIME",
    "RAG_DOCUMENT_LANGUAGE", "OLLAMA_NUM_CTX", "OLLAMA_NUM_PREDICT",
    "RAG_MAX_CONTEXT_CHARS", "RAG_CHUNK_CHARS", "RAG_MIN_VECTOR_SIMILARITY",
    "RAG_USE_CROSS_ENCODER", "RAG_CROSS_ENCODER_MODEL",
    "RAG_CROSS_ENCODER_CANDIDATES",
]


@pytest.fixture
def reload_config(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)

    def reload():
        return importlib.reload(config)

    yield reload
    monkeypatch.undo()
    importlib.reload(config)


def test_default_models_are_gemma_and_qwen3_embedding(reload_config):
    settings = reload_config()
    assert settings.ANSWER_MODEL == "gemma4:12b"
    assert settings.EMBEDDING_MODEL == "qwen3-embedding:0.6b"


def test_answer_model_env_variable_overrides_default(reload_config, monkeypatch):
    monkeypatch.setenv("ANSWER_MODEL", "llama3:8b")
    assert reload_config().ANSWER_MODEL == "llama3:8b"


def test_old_ollama_model_env_variable_still_works(reload_config, monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "old-model:1b")
    assert reload_config().ANSWER_MODEL == "old-model:1b"


def test_answer_model_env_beats_old_ollama_model_env(reload_config, monkeypatch):
    monkeypatch.setenv("ANSWER_MODEL", "new:1b")
    monkeypatch.setenv("OLLAMA_MODEL", "old:1b")
    assert reload_config().ANSWER_MODEL == "new:1b"


def test_embedding_model_env_variable_overrides_default(reload_config, monkeypatch):
    monkeypatch.setenv("EMBEDDING_MODEL", "bge-m3")
    assert reload_config().EMBEDDING_MODEL == "bge-m3"


def test_timeout_defaults_to_600_and_env_overrides(reload_config, monkeypatch):
    assert reload_config().OLLAMA_TIMEOUT == 600
    monkeypatch.setenv("OLLAMA_TIMEOUT", "30")
    assert reload_config().OLLAMA_TIMEOUT == 30


def test_read_and_connect_timeout_defaults_and_overrides(reload_config, monkeypatch):
    settings = reload_config()
    assert settings.OLLAMA_CONNECT_TIMEOUT == 10
    assert settings.OLLAMA_READ_TIMEOUT == 600
    monkeypatch.setenv("OLLAMA_CONNECT_TIMEOUT", "5")
    monkeypatch.setenv("OLLAMA_READ_TIMEOUT", "90")
    settings = reload_config()
    assert settings.OLLAMA_CONNECT_TIMEOUT == 5
    assert settings.OLLAMA_READ_TIMEOUT == 90


def test_numeric_hyperparameters_are_clamped_to_upper_limits(reload_config, monkeypatch):
    monkeypatch.setenv("RAG_TOP_K", "500")
    monkeypatch.setenv("OLLAMA_NUM_CTX", "999999")
    monkeypatch.setenv("OLLAMA_NUM_PREDICT", "999999")
    monkeypatch.setenv("RAG_MAX_CONTEXT_CHARS", "999999")
    settings = reload_config()
    assert settings.TOP_K == 50
    assert settings.NUM_CTX == 32768
    assert settings.NUM_PREDICT == 4000
    assert settings.MAX_CONTEXT_CHARS == 40000


def test_vector_similarity_threshold_defaults_and_env_override(reload_config, monkeypatch):
    assert reload_config().RAG_MIN_VECTOR_SIMILARITY == 0.65
    monkeypatch.setenv("RAG_MIN_VECTOR_SIMILARITY", "0.72")
    assert reload_config().RAG_MIN_VECTOR_SIMILARITY == 0.72


def test_cross_encoder_defaults_on_and_can_be_disabled(reload_config, monkeypatch):
    assert reload_config().USE_CROSS_ENCODER is True
    monkeypatch.setenv("RAG_USE_CROSS_ENCODER", "false")
    assert reload_config().USE_CROSS_ENCODER is False


def test_menu_waiting_time_defaults_to_60_and_env_overrides(reload_config, monkeypatch):
    assert reload_config().WAITING_TIME == 60
    monkeypatch.setenv("RAG_WAITING_TIME", "15")
    assert reload_config().WAITING_TIME == 15


def test_document_language_defaults_to_lt_and_env_overrides(reload_config, monkeypatch):
    assert reload_config().DOCUMENT_LANGUAGE == "lt"
    monkeypatch.setenv("RAG_DOCUMENT_LANGUAGE", "en")
    assert reload_config().DOCUMENT_LANGUAGE == "en"


def test_numeric_settings_can_be_set_by_env(reload_config, monkeypatch):
    monkeypatch.setenv("RAG_TOP_K", "9")
    monkeypatch.setenv("OLLAMA_TEMPERATURE", "0.5")
    settings = reload_config()
    assert settings.TOP_K == 9
    assert settings.TEMPERATURE == 0.5


def test_docs_folder_is_inside_project_root():
    assert config.DOCS_DIR == config.PROJECT_ROOT / "docs"


def test_only_qwen3_embedding_uses_instruction():
    assert config.INSTRUCTION_MODELS == ("qwen3-embedding",)


def test_system_prompt_is_in_config():
    assert "Lithuanian labour law" in config.SYSTEM_PROMPT
