from __future__ import annotations

import sys
from pathlib import Path
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import main as main_module
import raglib.command
import raglib.ollama_client

INSTALLED = [
    {"name": "gemma4:12b", "capabilities": ["completion"]},
    {"name": "qwen3-embedding:0.6b", "capabilities": ["embedding"]},
]


def feed_inputs(monkeypatch, answers):
    remaining = list(answers)

    def fake_input(prompt=""):
        return remaining.pop(0)

    monkeypatch.setattr("builtins.input", fake_input)
    return remaining


@pytest.fixture(autouse=True)
def no_ollama(monkeypatch):
    monkeypatch.setattr(raglib.ollama_client, "list_installed_models", lambda: INSTALLED)
    monkeypatch.setattr(main_module, "list_installed_models", lambda: INSTALLED)
    monkeypatch.setattr(main_module, "ensure_document_index", lambda model, language="lt": ({}, None))


@pytest.fixture(autouse=True)
def pipeline_must_not_run(monkeypatch):
    """The menu must go through run([...]); a direct pipeline call would reach real Ollama."""
    def refuse(*args, **kwargs):
        raise AssertionError("the menu called the pipeline directly")

    for name in ("ask_question", "build_search_index", "load_checked_index", "run_examples"):
        monkeypatch.setattr(main_module, name, refuse, raising=False)


def test_main_with_arguments_hands_them_to_command_run(monkeypatch):
    seen = []

    def fake_run(argv=None):
        seen.append(argv)
        return 0

    monkeypatch.setattr(raglib.command, "run", fake_run)
    monkeypatch.setattr(main_module, "run", fake_run)
    assert main_module.main(["models"]) == 0
    assert seen == [["models"]]


def test_main_stops_when_a_required_model_is_missing(monkeypatch, capsys):
    monkeypatch.setattr(
        main_module,
        "list_installed_models",
        lambda: [{"name": "gemma4:12b", "capabilities": ["completion"]}],
    )
    assert main_module.main(["models"]) == 1
    assert "qwen3-embedding:0.6b" in capsys.readouterr().err


def test_main_retrieve_only_does_not_require_an_answer_model(monkeypatch):
    installed = [{"name": "qwen3-embedding:0.6b", "capabilities": ["embedding"]}]
    monkeypatch.setattr(main_module, "list_installed_models", lambda: installed)
    seen = []
    monkeypatch.setattr(main_module, "run", lambda argv=None: seen.append(argv) or 0)

    assert main_module.main(["ask", "--retrieve-only"]) == 0
    assert seen == [["ask", "--retrieve-only"]]


def test_main_configured_retrieve_only_does_not_require_an_answer_model(monkeypatch):
    installed = [{"name": "qwen3-embedding:0.6b", "capabilities": ["embedding"]}]
    monkeypatch.setattr(main_module.config, "RETRIEVE_ONLY", True)
    monkeypatch.setattr(main_module, "list_installed_models", lambda: installed)
    seen = []
    monkeypatch.setattr(main_module, "run", lambda argv=None: seen.append(argv) or 0)

    assert main_module.main(["ask", "question"]) == 0
    assert seen == [["ask", "question"]]


def test_main_stops_when_a_required_model_has_the_wrong_capability(monkeypatch, capsys):
    monkeypatch.setattr(
        main_module,
        "list_installed_models",
        lambda: [
            {"name": "gemma4:12b", "capabilities": ["embedding"]},
            {"name": "qwen3-embedding:0.6b", "capabilities": ["embedding"]},
        ],
    )
    assert main_module.main(["models"]) == 1
    assert "gemma4:12b" in capsys.readouterr().err


def test_show_menu_prints_current_models_and_options(capsys):
    main_module.show_menu("llama3:8b", "bge-m3")
    out = capsys.readouterr().out.lower()
    assert "llama3:8b" in out
    assert "bge-m3" in out
    for option in ("choose", "build", "ask", "example", "exit"):
        assert option in out


def test_menu_exit_option_stops_the_loop(monkeypatch):
    remaining = feed_inputs(monkeypatch, ["1", "6"])
    main_module.main_process()
    assert remaining == []


def test_menu_choice_times_out_and_returns_exit(monkeypatch, capsys):
    def slow_input(prompt=""):
        time.sleep(0.05)
        return "1"

    monkeypatch.setattr("builtins.input", slow_input)
    assert main_module.read_menu_choice(0.01) == "6"
    assert "Exiting" in capsys.readouterr().out


def test_menu_choice_returns_entered_option(monkeypatch):
    remaining = feed_inputs(monkeypatch, ["3"])
    assert main_module.read_menu_choice(1) == "3"
    assert remaining == []


def test_menu_choose_models_uses_choose_from_list_and_shows_choice(monkeypatch, capsys):
    picks = iter(["llama3:8b", "bge-m3"])
    titles = []

    def fake_choose(title, names, default):
        titles.append(title)
        return next(picks)

    monkeypatch.setattr(main_module, "choose_from_list", fake_choose)
    feed_inputs(monkeypatch, ["1", "1", "6"])
    main_module.main_process()
    assert len(titles) == 2
    out = capsys.readouterr().out
    assert out.rfind("llama3:8b") != -1
    assert out.rfind("bge-m3") != -1


def test_menu_invalid_option_keeps_the_loop_going(monkeypatch):
    remaining = feed_inputs(monkeypatch, ["1", "9", "abc", "6"])
    main_module.main_process()
    assert remaining == []


@pytest.fixture
def commands_run(monkeypatch):
    """Record every command the menu runs instead of running it."""
    seen = []

    def fake_run(argv=None):
        seen.append(argv)
        return 0

    monkeypatch.setattr(main_module, "run", fake_run)
    return seen


def choose_these_models(monkeypatch, answer_model, embedding_model):
    picks = iter([answer_model, embedding_model])
    monkeypatch.setattr(main_module, "choose_from_list", lambda title, names, default: next(picks))


def test_menu_ask_runs_the_ask_command_with_the_default_models(monkeypatch, commands_run):
    feed_inputs(monkeypatch, ["1", "3", "How long is probation?", "6"])
    main_module.main_process()
    assert commands_run == [[
        "ask", "How long is probation?",
        "--answer-model", main_module.config.ANSWER_MODEL,
        "--embedding-model", main_module.config.EMBEDDING_MODEL,
        "--document-language", "lt",
    ]]


def test_menu_ask_uses_the_models_chosen_in_option_1(monkeypatch, commands_run):
    choose_these_models(monkeypatch, "llama3:8b", "bge-m3")
    feed_inputs(monkeypatch, ["1", "1", "3", "How long is probation?", "6"])
    main_module.main_process()
    assert commands_run == [[
        "ask", "How long is probation?",
        "--answer-model", "llama3:8b", "--embedding-model", "bge-m3",
        "--document-language", "lt",
    ]]


def test_menu_build_index_uses_the_embedding_model_chosen_in_option_1(monkeypatch, commands_run):
    choose_these_models(monkeypatch, "llama3:8b", "bge-m3")
    feed_inputs(monkeypatch, ["1", "1", "2", "6"])
    main_module.main_process()
    assert len(commands_run) == 1
    assert commands_run[0][0] == "build-index"
    assert "bge-m3" in commands_run[0]
    assert "lt" in commands_run[0]
    assert "llama3:8b" not in commands_run[0]


def test_menu_examples_use_both_models_chosen_in_option_1(monkeypatch, commands_run):
    choose_these_models(monkeypatch, "llama3:8b", "bge-m3")
    feed_inputs(monkeypatch, ["1", "1", "5", "6"])
    main_module.main_process()
    assert len(commands_run) == 1
    assert commands_run[0][0] == "examples"
    assert "llama3:8b" in commands_run[0]
    assert "bge-m3" in commands_run[0]
    assert "lt" in commands_run[0]


def test_menu_append_keyword_mappings_in_batch(monkeypatch, commands_run):
    feed_inputs(monkeypatch, [
        "1",
        "4",
        "3",
        "I was fired",
        "I quit",
        "no longer available",
        "6",
    ])
    main_module.main_process()
    assert commands_run == [[
        "keyword-mappings",
        "I was fired",
        "I quit",
        "no longer available",
        "--count",
        "3",
        "--answer-model",
        main_module.config.ANSWER_MODEL,
    ]]


def test_menu_ask_with_an_empty_question_runs_nothing(monkeypatch, commands_run, capsys):
    feed_inputs(monkeypatch, ["1", "3", "   ", "6"])
    main_module.main_process()
    assert commands_run == []
    assert "question" in capsys.readouterr().out.lower()


def test_menu_keeps_going_after_a_command_fails(monkeypatch):
    seen = []

    def failing_run(argv=None):
        seen.append(argv)
        return 1

    monkeypatch.setattr(main_module, "run", failing_run)
    remaining = feed_inputs(monkeypatch, ["1", "2", "2", "6"])
    main_module.main_process()
    assert remaining == []
    assert len(seen) == 2
