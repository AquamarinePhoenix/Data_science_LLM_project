from __future__ import annotations

import pytest

from raglib import models

INSTALLED = [
    {"name": "gemma4:12b", "capabilities": ["completion", "vision"]},
    {"name": "qwen3-embedding:0.6b", "capabilities": ["embedding"]},
    {"name": "bge-m3", "capabilities": ["embedding"]},
    {"name": "llama3:8b", "capabilities": ["completion"]},
]


def type_answers(monkeypatch, answers):
    remaining = list(answers)
    monkeypatch.setattr("builtins.input", lambda prompt="": remaining.pop(0))


def test_answer_models_are_the_completion_ones_sorted():
    assert models.answer_model_names(INSTALLED) == ["gemma4:12b", "llama3:8b"]


def test_embedding_models_are_the_embedding_ones_sorted():
    assert models.embedding_model_names(INSTALLED) == ["bge-m3", "qwen3-embedding:0.6b"]


def test_model_without_capabilities_is_in_neither_list():
    installed = [{"name": "odd", "capabilities": []}]
    assert models.answer_model_names(installed) == []
    assert models.embedding_model_names(installed) == []


def test_installed_model_passes_check():
    models.check_model_is_installed("bge-m3", ["bge-m3", "gemma4:12b"], "embedding")


def test_missing_model_error_names_model_available_ones_and_pull_command():
    with pytest.raises(ValueError) as error:
        models.check_model_is_installed("nomic", ["bge-m3", "other"], "embedding")
    message = str(error.value)
    assert "nomic" in message
    assert "bge-m3" in message
    assert "other" in message
    assert "ollama pull nomic" in message


def test_enter_keeps_the_default(monkeypatch):
    type_answers(monkeypatch, [""])
    assert models.choose_from_list("Answer model", ["a", "b"], "b") == "b"


def test_valid_number_picks_that_model(monkeypatch):
    type_answers(monkeypatch, ["1"])
    assert models.choose_from_list("Answer model", ["a", "b"], "b") == "a"


def test_invalid_entry_then_valid_number_picks_the_model(monkeypatch):
    type_answers(monkeypatch, ["banana", "2"])
    assert models.choose_from_list("Answer model", ["a", "b"], "a") == "b"


def test_out_of_range_number_asks_again(monkeypatch):
    type_answers(monkeypatch, ["9", "0", "1"])
    assert models.choose_from_list("Answer model", ["a", "b"], "b") == "a"


def test_menu_prints_title_names_and_marks_default(monkeypatch, capsys):
    type_answers(monkeypatch, [""])
    models.choose_from_list("Answer model", ["a", "b"], "b")
    shown = capsys.readouterr().out
    assert "Answer model" in shown
    assert "1" in shown and "a" in shown
    assert "default" in shown.lower()


def test_full_model_name_adds_latest_to_a_bare_name():
    assert models.full_model_name("bge-m3") == "bge-m3:latest"


def test_full_model_name_keeps_an_existing_tag():
    assert models.full_model_name("gemma4:12b") == "gemma4:12b"
    assert models.full_model_name("bge-m3:latest") == "bge-m3:latest"


def test_bare_name_is_accepted_when_latest_is_installed():
    models.check_model_is_installed("bge-m3", ["bge-m3:latest", "gemma4:12b"], "embedding")


def test_bare_name_is_refused_when_only_another_tag_is_installed():
    with pytest.raises(ValueError, match="bge-m3"):
        models.check_model_is_installed("bge-m3", ["bge-m3:567m"], "embedding")


def test_empty_list_gives_a_clear_error_naming_the_title(monkeypatch):
    type_answers(monkeypatch, [])
    with pytest.raises(ValueError, match="No Embedding model installed"):
        models.choose_from_list("Embedding model", [], "bge-m3")


def test_default_that_is_not_installed_falls_back_to_the_first_name(monkeypatch, capsys):
    type_answers(monkeypatch, [""])
    assert models.choose_from_list("Answer model", ["a", "b"], "missing") == "a"
    assert "(default)" in capsys.readouterr().out
