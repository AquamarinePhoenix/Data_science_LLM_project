from __future__ import annotations

import json

import numpy as np
import pytest

import raglib.command as command
from raglib import config
from raglib.command import print_result, run

INSTALLED = [
    {"name": "gemma4:12b", "capabilities": ["completion"]},
    {"name": "llama3:8b", "capabilities": ["completion"]},
    {"name": "qwen3-embedding:0.6b", "capabilities": ["embedding"]},
    {"name": "bge-m3", "capabilities": ["embedding"]},
]

RECORD = {
    "question": "How long is probation?",
    "language": "en",
    "version": {"valid_from": "2026-11-01", "valid_to": None, "source_file": "code.docx"},
    "retrieved": [
        {"article": "36", "title": "Probation", "source_file": "code.docx", "valid_from": "2026-11-01",
         "valid_to": None, "score": 0.91, "used_in_prompt": True},
    ],
    "answer": "Three months [36]",
    "quotes": [
        {"article": "36", "quote": "exact words", "verified": True, "added_by_program": False},
        {"article": "36", "quote": "made up words", "verified": False, "added_by_program": False},
    ],
    "notice": "Not legal advice.",
    "models": {"answer": "llama3:8b", "embedding": "bge-m3"},
    "elapsed_seconds": 1.5,
    "tokens": {"prompt": 10, "answer": 5, "total": 15},
}


@pytest.fixture
def calls(monkeypatch):
    seen = {"ask": [], "build": []}

    def fake_ask(question, run_settings, metadata, embeddings, **kwargs):
        seen["ask"].append((question, run_settings))
        return RECORD

    monkeypatch.setattr(command, "list_installed_models", lambda: INSTALLED)
    monkeypatch.setattr(command, "ask_question", fake_ask)
    monkeypatch.setattr(command, "load_checked_index", lambda model: ({}, np.zeros((1, 2))))
    monkeypatch.setattr(command, "ensure_document_index", lambda model, language="lt": ({}, np.zeros((1, 2))))
    monkeypatch.setattr(
        command,
        "build_search_index",
        lambda model, document_language="lt":
            seen["build"].append(model) or {},
    )
    return seen


def test_ask_passes_chosen_models_on(calls):
    run(["ask", "question", "--answer-model", "llama3:8b", "--embedding-model", "bge-m3"])
    assert len(calls["ask"]) == 1
    settings = calls["ask"][0][1]
    assert calls["ask"][0][0] == "question"
    assert settings["answer_model"] == "llama3:8b"
    assert settings["embedding_model"] == "bge-m3:latest"


def test_uninstalled_answer_model_is_refused_with_its_name(calls, capsys):
    assert run(["ask", "question", "--answer-model", "nothere:1b"]) == 1
    error = capsys.readouterr().err
    assert "nothere:1b" in error
    assert "answer" in error
    assert calls["ask"] == []


def test_uninstalled_embedding_model_is_refused_with_its_name(calls, capsys):
    assert run(["ask", "question", "--embedding-model", "nothere"]) == 1
    error = capsys.readouterr().err
    assert "nothere" in error
    assert "embedding" in error
    assert calls["ask"] == []


def test_bare_model_name_is_accepted_when_latest_is_installed(calls, monkeypatch):
    installed = [
        {"name": "gemma4:12b", "capabilities": ["completion"]},
        {"name": "bge-m3:latest", "capabilities": ["embedding"]},
    ]
    monkeypatch.setattr(command, "list_installed_models", lambda: installed)
    assert run(["ask", "question", "--answer-model", "gemma4:12b", "--embedding-model", "bge-m3"]) == 0
    assert calls["ask"][0][1]["embedding_model"] == "bge-m3:latest"


def test_settings_for_a_command_without_answer_model_do_not_check_the_answer_model(monkeypatch):
    only_embedding = [{"name": "qwen3-embedding:0.6b", "capabilities": ["embedding"]}]
    monkeypatch.setattr(command, "list_installed_models", lambda: only_embedding)
    args = command.build_parser().parse_args(["retrieve"])
    settings = command.make_settings_from_arguments(args, needs_answer_model=False)
    assert settings["embedding_model"] == "qwen3-embedding:0.6b"


def test_settings_for_a_command_with_an_answer_model_refuse_one_that_is_missing(monkeypatch):
    only_embedding = [{"name": "qwen3-embedding:0.6b", "capabilities": ["embedding"]}]
    monkeypatch.setattr(command, "list_installed_models", lambda: only_embedding)
    args = command.build_parser().parse_args(["ask", "question"])
    with pytest.raises(ValueError, match=config.ANSWER_MODEL):
        command.make_settings_from_arguments(args, needs_answer_model=True)


def test_every_command_has_the_flags_the_settings_need():
    parser = command.build_parser()
    commands = [
        ["build-index"], ["versions"], ["models"], ["ask", "q"], ["chat"], ["examples"], ["retrieve"],
        ["keyword-mapping", "I was fired"], ["compare-summary"],
    ]
    for argv in commands:
        args = parser.parse_args(argv)
        for name in (
            "answer_model", "embedding_model", "valid_from", "word_list",
            "keyword_bonus", "use_cross_encoder", "use_summary",
        ):
            assert hasattr(args, name), f"{argv[0]} has no {name}"


def test_cross_encoder_flag_defaults_none_and_can_be_disabled():
    parser = command.build_parser()
    default_args = parser.parse_args(["ask", "question"])
    disabled_args = parser.parse_args(["ask", "question", "--no-cross-encoder"])
    assert default_args.use_cross_encoder is None
    assert disabled_args.use_cross_encoder is False


def test_expected_errors_are_defined_once_in_command():
    assert set(command.EXPECTED_ERRORS) >= {RuntimeError, ValueError, FileNotFoundError}


def test_an_expected_error_gives_exit_code_1_and_a_message(calls, monkeypatch, capsys):
    def broken(model, language="lt"):
        raise RuntimeError("The search index is out of date")

    monkeypatch.setattr(command, "ensure_document_index", broken)
    assert run(["ask", "question"]) == 1
    assert "The search index is out of date" in capsys.readouterr().err


def test_models_command_prints_installed_answer_and_embedding_models(calls, capsys):
    run(["models"])
    out = capsys.readouterr().out
    for name in ("gemma4:12b", "llama3:8b", "qwen3-embedding:0.6b", "bge-m3"):
        assert name in out


def test_build_index_builds_for_the_chosen_embedding_model(calls):
    run(["build-index", "--embedding-model", "bge-m3"])
    assert calls["build"] == ["bge-m3:latest"]


def test_keyword_mapping_command_extracts_with_answer_model(tmp_path, monkeypatch, capsys):
    mapping_file = tmp_path / "keyword_mapping.json"
    monkeypatch.setattr(config, "KEYWORD_MAPPING_FILE", mapping_file)
    monkeypatch.setattr(command, "list_installed_models", lambda: INSTALLED)
    seen = []
    monkeypatch.setattr(
        command,
        "extract_keyword_mappings",
        lambda text, model: seen.append((text, model)) or [
            {
                "original_query": "fired",
                "translated_query": "fired",
                "keyword_mapped_en": "termination of employment",
                "keyword_mapped_lt": "darbo sutarties nutraukimas",
            }
        ],
    )

    assert run([
        "keyword-mapping",
        "I was fired",
        "--answer-model",
        "gemma4:12b",
    ]) == 0
    assert seen == [("I was fired", "gemma4:12b")]
    assert "Added keyword mapping" in capsys.readouterr().out
    assert json.loads(mapping_file.read_text(encoding="utf-8")) == [
        {
            "original_query": "fired",
            "translated_query": "fired",
            "keyword_mapped_en": "termination of employment",
            "keyword_mapped_lt": "darbo sutarties nutraukimas",
        }
    ]


def test_batch_mapping_progress_names_worker_and_input(capsys):
    command.batch_mapping_progress("started", 2, 3, 5)
    out = capsys.readouterr().out
    assert "Worker 2" in out
    assert "Input 3" in out


def test_batch_keyword_mapping_command_runs_parallel_and_appends(tmp_path, monkeypatch, capsys):
    mapping_file = tmp_path / "keyword_mapping.json"
    monkeypatch.setattr(config, "KEYWORD_MAPPING_FILE", mapping_file)
    monkeypatch.setattr(command, "list_installed_models", lambda: INSTALLED)
    seen = []

    def fake_parallel(texts, model, max_workers, progress=None):
        seen.append((texts, model, max_workers))
        return [
            {"original_query": "fired", "translated_query": "fired", "keyword_mapped_en": "termination", "keyword_mapped_lt": "nutraukimas"},
            {"original_query": "quit", "translated_query": "quit", "keyword_mapped_en": "resignation", "keyword_mapped_lt": "atsistatydinimas"},
        ]

    monkeypatch.setattr(command, "extract_keyword_mappings_parallel", fake_parallel)

    assert run([
        "keyword-mappings",
        "I was fired",
        "I quit",
        "--count",
        "2",
        "--answer-model",
        "gemma4:12b",
    ]) == 0

    assert seen == [
        (["I was fired", "I quit"], "gemma4:12b", 4)
    ]
    assert "Added keyword mapping" in capsys.readouterr().out
    assert len(json.loads(mapping_file.read_text(encoding="utf-8"))) == 2


def test_print_result_shows_models_answer_sources_and_quote_statuses(capsys):
    print_result(RECORD)
    out = capsys.readouterr().out
    assert "llama3:8b" in out
    assert "bge-m3" in out
    assert "Three months [36]" in out
    assert "Article 36" in out
    assert "verified" in out.lower()
    assert "NOT VERIFIED" in out


def test_print_result_marks_a_cited_article_with_superscript_number(capsys):
    record = {
        **RECORD,
        "answer": "See [72¹].",
        "retrieved": [
            {**RECORD["retrieved"][0], "article": "72¹"},
            {**RECORD["retrieved"][0], "article": "5"},
        ],
    }
    print_result(record)
    lines = capsys.readouterr().out.splitlines()
    cited = [number for number, line in enumerate(lines) if "cited in the answer" in line]
    assert len(cited) == 1
    assert "Article 72¹" in lines[cited[0] - 1]


# summary switch and comparison (issue #18)

def test_ask_uses_the_summary_from_config_by_default(calls, monkeypatch):
    monkeypatch.setattr(config, "USE_SUMMARY", True)
    run(["ask", "question"])
    assert calls["ask"][0][1]["use_summary"] is True


def test_no_summary_flag_switches_the_summary_off(calls, monkeypatch):
    monkeypatch.setattr(config, "USE_SUMMARY", True)
    run(["ask", "question", "--no-summary"])
    assert calls["ask"][0][1]["use_summary"] is False


def test_chat_and_examples_accept_the_no_summary_flag():
    parser = command.build_parser()
    assert parser.parse_args(["chat", "--no-summary"]).use_summary is False
    assert parser.parse_args(["examples", "--no-summary"]).use_summary is False
    assert parser.parse_args(["examples"]).use_summary is None


def test_compare_summary_runs_the_comparison_with_the_chosen_models(calls, monkeypatch):
    seen = []
    monkeypatch.setattr(command, "run_summary_comparison", lambda settings: seen.append(settings))
    assert run(["compare-summary", "--answer-model", "llama3:8b"]) == 0
    assert seen[0]["answer_model"] == "llama3:8b"


def test_print_result_shows_the_summary_words_status_and_limits(capsys):
    record = {**RECORD, "summary": {"words": 34, "status": "ok", "min_words": 15, "max_words": 60}}
    print_result(record)
    assert "Summary: 34 words, ok (limit 15-60 words)" in capsys.readouterr().out


def test_print_result_shows_a_summary_that_is_off(capsys):
    record = {**RECORD, "summary": {"words": None, "status": "off", "min_words": 15, "max_words": 60}}
    print_result(record)
    assert "Summary: off" in capsys.readouterr().out


def test_print_result_shows_a_missing_summary_with_its_limits(capsys):
    record = {**RECORD, "summary": {"words": None, "status": "missing", "min_words": 15, "max_words": 60}}
    print_result(record)
    assert "Summary: missing (limit 15-60 words)" in capsys.readouterr().out


def test_print_result_shows_no_quote_for_a_not_found_answer(capsys):
    record = {**RECORD, "summary": {"words": None, "status": "no quote", "min_words": 15, "max_words": 60}}
    print_result(record)
    assert "Summary: no quote" in capsys.readouterr().out
