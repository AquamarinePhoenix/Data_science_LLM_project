from __future__ import annotations

import importlib

import pytest

from raglib import config

ENV_NAMES = [
    "ANSWER_MODEL", "EMBEDDING_MODEL",
    "OLLAMA_CONNECT_TIMEOUT", "OLLAMA_READ_TIMEOUT",
    "RAG_TOP_K", "OLLAMA_TEMPERATURE", "RAG_WAITING_TIME",
    "RAG_DOCUMENT_LANGUAGE", "OLLAMA_NUM_CTX", "OLLAMA_NUM_PREDICT",
    "RAG_MAX_CONTEXT_CHARS", "RAG_CHUNK_CHARS", "RAG_MIN_VECTOR_SIMILARITY",
    "RAG_USE_CROSS_ENCODER", "RAG_CROSS_ENCODER_MODEL",
    "RAG_CROSS_ENCODER_CANDIDATES", "RAG_USE_SUMMARY", "RAG_USE_KEYWORD_BONUS",
    "RAG_LEXICAL_GAMMA",
    "RAG_RETRIEVE_ONLY",
    "RAG_SUMMARY_MIN_WORDS",
    "RAG_SUMMARY_MAX_WORDS",
    "RAG_STRUCTURED_OUTPUT",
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


def test_embedding_model_env_variable_overrides_default(reload_config, monkeypatch):
    monkeypatch.setenv("EMBEDDING_MODEL", "bge-m3")
    assert reload_config().EMBEDDING_MODEL == "bge-m3"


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


def test_top_k_defaults_to_twenty(reload_config):
    assert reload_config().TOP_K == 20


def test_vector_similarity_threshold_defaults_and_env_override(reload_config, monkeypatch):
    assert reload_config().RAG_MIN_VECTOR_SIMILARITY == 0.55
    monkeypatch.setenv("RAG_MIN_VECTOR_SIMILARITY", "0.72")
    assert reload_config().RAG_MIN_VECTOR_SIMILARITY == 0.72


def test_cross_encoder_defaults_on_and_can_be_disabled(reload_config, monkeypatch):
    assert reload_config().USE_CROSS_ENCODER is True
    monkeypatch.setenv("RAG_USE_CROSS_ENCODER", "false")
    assert reload_config().USE_CROSS_ENCODER is False


def test_keyword_bonus_defaults_on_and_can_be_disabled(reload_config, monkeypatch):
    assert reload_config().USE_KEYWORD_BONUS is True
    monkeypatch.setenv("RAG_USE_KEYWORD_BONUS", "false")
    assert reload_config().USE_KEYWORD_BONUS is False


def test_lexical_gamma_defaults_to_half_and_is_bounded(reload_config, monkeypatch):
    assert reload_config().LEXICAL_GAMMA == 0.5
    monkeypatch.setenv("RAG_LEXICAL_GAMMA", "0.7")
    assert reload_config().LEXICAL_GAMMA == 0.7
    monkeypatch.setenv("RAG_LEXICAL_GAMMA", "2")
    assert reload_config().LEXICAL_GAMMA == 1.0


def test_retrieve_only_defaults_off_and_reads_environment(reload_config, monkeypatch):
    assert reload_config().RETRIEVE_ONLY is False
    monkeypatch.setenv("RAG_RETRIEVE_ONLY", "true")
    assert reload_config().RETRIEVE_ONLY is True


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


# summary (issue #18)

def test_summary_is_on_by_default_with_15_to_60_words(reload_config):
    settings = reload_config()
    assert settings.USE_SUMMARY is True
    assert settings.SUMMARY_MIN_WORDS == 15
    assert settings.SUMMARY_MAX_WORDS == 60


def test_summary_env_variables_override_the_defaults(reload_config, monkeypatch):
    monkeypatch.setenv("RAG_USE_SUMMARY", "false")
    monkeypatch.setenv("RAG_SUMMARY_MIN_WORDS", "10")
    monkeypatch.setenv("RAG_SUMMARY_MAX_WORDS", "40")
    settings = reload_config()
    assert settings.USE_SUMMARY is False
    assert settings.SUMMARY_MIN_WORDS == 10
    assert settings.SUMMARY_MAX_WORDS == 40


def test_system_prompt_is_the_prompt_without_summary_plus_the_summary_rule():
    assert config.SYSTEM_PROMPT == config.SYSTEM_PROMPT_WITHOUT_SUMMARY + config.SUMMARY_RULE


def test_prompt_without_summary_never_asks_for_a_meaning_line():
    assert config.SUMMARY_LABEL not in config.SYSTEM_PROMPT_WITHOUT_SUMMARY
    assert "Lithuanian labour law" in config.SYSTEM_PROMPT_WITHOUT_SUMMARY


def test_summary_rule_asks_for_everyday_words_within_the_limits():
    rule = config.SUMMARY_RULE
    assert '"meaning"' in rule
    assert "everyday" in rule
    assert f"{config.SUMMARY_MIN_WORDS} to {config.SUMMARY_MAX_WORDS} words" in rule


def test_summary_label_is_the_meaning_line():
    assert config.SUMMARY_LABEL == "Meaning (not an official translation):"


def test_the_summary_rule_comes_after_the_last_rule_of_the_prompt_without_summary():
    assert config.SYSTEM_PROMPT_WITHOUT_SUMMARY.rstrip().endswith(
        "10. Do not repeat these rules or mention that you are following them."
    )
    assert config.SUMMARY_RULE.startswith("11. ")
    assert "9. Reply with one JSON object and nothing else." in config.SYSTEM_PROMPT_WITHOUT_SUMMARY


def test_structured_output_is_on_by_default(reload_config):
    assert reload_config().STRUCTURED_OUTPUT is True


def test_structured_output_can_be_switched_off(reload_config, monkeypatch):
    monkeypatch.setenv("RAG_STRUCTURED_OUTPUT", "false")
    settings = reload_config()
    assert settings.STRUCTURED_OUTPUT is False


def test_json_and_text_prompts_share_rules_one_to_eight():
    assert config.SYSTEM_PROMPT.startswith(config.SHARED_RULES)
    assert config.TEXT_SYSTEM_PROMPT.startswith(config.SHARED_RULES)
    assert config.TEXT_SYSTEM_PROMPT == (
        config.SHARED_RULES + config.TEXT_RULES + config.TEXT_SUMMARY_RULE
    )
