from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from raglib import config
import raglib.pipeline as pipeline
from raglib.articles import Article, LawVersion
from raglib.pipeline import (
    ask_question,
    load_checked_index,
    make_run_settings,
    run_retrieval_check,
    run_stage,
)


@pytest.fixture(autouse=True)
def quiet_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LOGS_DIR", tmp_path / "logs")
    messages = []
    monkeypatch.setattr(pipeline, "write_to_log", lambda text, run_id=None: messages.append(text))
    return messages


VERSION = {"valid_from": "2026-11-01", "valid_to": None, "name": "code.docx"}
METADATA = {"created_at": "2026-11-02T10:00:00"}


def fake_retrieved():
    return [
        {"chunk_id": "36-0", "article": "36", "title": "Probation", "score": 0.9},
        {"chunk_id": "37-0", "article": "37", "title": "Other", "score": 0.5},
    ]


def fake_answer(question, retrieved, version, answer_model):
    return {
        "answer": "Three months",
        "language": "en",
        "notice": "Not legal advice.",
        "used_passages": [retrieved[0]],
        "ollama_response": {"prompt_eval_count": 10, "eval_count": 5},
        "prompt": "the prompt",
    }


def fake_check_quotes(question, answer_result, answer_model):
    return {
        **answer_result,
        "answer": "Three months [36]",
        "quotes": [{"article": "36", "quote": "x", "verified": True, "added_by_program": False}],
    }


def stage_names(messages):
    """Names of the stages that were started, in order."""
    prefix = "Starting stage: "
    return [text[len(prefix):] for text in messages if text.startswith(prefix)]


# run_stage

def test_run_stage_returns_result_and_logs_start_and_completion(quiet_logs):
    assert run_stage("Load", lambda: 42, "run") == 42
    assert "Starting" in quiet_logs[0] and "Load" in quiet_logs[0]
    assert "Completed" in quiet_logs[1] and "Load" in quiet_logs[1]


def test_run_stage_logs_failure_and_reraises(quiet_logs):
    def broken():
        raise ValueError("bad thing")

    with pytest.raises(ValueError):
        run_stage("Load", broken, "run")
    assert "FAILED" in quiet_logs[1]
    assert "bad thing" in quiet_logs[1]


# make_run_settings

def test_make_run_settings_fills_defaults_from_config(monkeypatch):
    monkeypatch.setattr(config, "LAW_VALID_FROM", None)
    settings = make_run_settings()
    assert settings["answer_model"] == config.ANSWER_MODEL
    assert settings["embedding_model"] == config.EMBEDDING_MODEL
    assert settings["use_word_list"] == config.USE_WORD_LIST
    assert settings["use_keyword_bonus"] == config.USE_KEYWORD_BONUS
    assert settings["use_cross_encoder"] == config.USE_CROSS_ENCODER
    assert settings["valid_from"] is None


def test_make_run_settings_keeps_given_values():
    settings = make_run_settings(
        answer_model="a:1", embedding_model="e:2", valid_from="2026-06-07",
        use_word_list=True, use_keyword_bonus=True, use_cross_encoder=False,
    )
    assert settings["answer_model"] == "a:1"
    assert settings["embedding_model"] == "e:2"
    assert settings["valid_from"] == "2026-06-07"
    assert settings["use_word_list"] is True
    assert settings["use_keyword_bonus"] is True
    assert settings["use_cross_encoder"] is False


def test_make_run_settings_adds_latest_to_bare_model_names():
    settings = make_run_settings(answer_model="gemma4", embedding_model="bge-m3")
    assert settings["answer_model"] == "gemma4:latest"
    assert settings["embedding_model"] == "bge-m3:latest"


def test_make_run_settings_fills_valid_from_from_config(monkeypatch):
    monkeypatch.setattr(config, "LAW_VALID_FROM", "2026-06-07")
    assert make_run_settings()["valid_from"] == "2026-06-07"


def test_make_run_settings_prefers_a_given_valid_from_over_config(monkeypatch):
    monkeypatch.setattr(config, "LAW_VALID_FROM", "2026-06-07")
    assert make_run_settings(valid_from="2025-01-01")["valid_from"] == "2025-01-01"


# load_checked_index

def test_load_checked_index_returns_index_when_no_problems(monkeypatch):
    embeddings = np.zeros((1, 2))
    monkeypatch.setattr(pipeline, "load_index", lambda model: (METADATA, embeddings))
    monkeypatch.setattr(pipeline, "find_index_problems", lambda metadata: [])
    metadata, loaded = load_checked_index("e:2")
    assert metadata == METADATA
    assert loaded is embeddings


def test_load_checked_index_lists_problems_and_build_command(monkeypatch):
    monkeypatch.setattr(pipeline, "load_index", lambda model: (METADATA, np.zeros((1, 2))))
    monkeypatch.setattr(pipeline, "find_index_problems", lambda metadata: ["docs changed", "file missing"])
    with pytest.raises(RuntimeError) as error:
        load_checked_index("e:2")
    message = str(error.value)
    assert "docs changed" in message
    assert "file missing" in message
    assert "build-index" in message


# build_search_index

@pytest.fixture
def build_setup(monkeypatch):
    """Fake the four steps of build_search_index; `calls` shows what each one got."""
    calls = {"order": [], "embed_model": None, "saved_model": None, "saved_with": None}
    laws = [
        LawVersion(
            tmp_name, valid_from, valid_to,
            [Article("1", "Title", "Text.", tmp_name.name, valid_from, valid_to)],
        )
        for tmp_name, valid_from, valid_to in [
            (Path("old_2026-06-07.docx"), "2026-06-07", "2026-10-31"),
            (Path("new_2026-11-01.pdf"), "2026-11-01", ""),
        ]
    ]
    chunks = [{"text": "one"}, {"text": "two"}]
    vectors = np.ones((2, 3))

    def fake_read(*args, **kwargs):
        calls["order"].append("read")
        return laws

    def fake_make_chunks(given_laws):
        calls["order"].append("chunks")
        assert given_laws == laws
        return chunks

    def fake_embed(texts, embedding_model):
        calls["order"].append("embed")
        calls["embed_model"] = embedding_model
        calls["texts"] = texts
        return vectors

    def fake_save(embedding_model, given_laws, given_chunks, given_vectors, *args, **kwargs):
        calls["order"].append("save")
        calls["saved_model"] = embedding_model
        calls["saved_with"] = (given_laws, given_chunks, given_vectors)
        return {"embedding_model": embedding_model, "newest_version": "2026-11-01"}

    monkeypatch.setattr(pipeline, "read_all_laws", fake_read)
    monkeypatch.setattr(pipeline, "make_chunks_for_laws", fake_make_chunks)
    monkeypatch.setattr(pipeline, "embed_texts", fake_embed)
    monkeypatch.setattr(pipeline, "save_index", fake_save)
    calls["laws"], calls["chunks"], calls["vectors"] = laws, chunks, vectors
    return calls


def test_build_search_index_runs_the_four_steps_in_order(build_setup):
    pipeline.build_search_index("e:2")
    assert build_setup["order"] == ["read", "chunks", "embed", "save"]


def test_build_search_index_logs_the_four_stages_in_order(build_setup, quiet_logs):
    pipeline.build_search_index("e:2")
    assert stage_names(quiet_logs) == [
        "1. Read law files", "2. Split into passages", "3. Embed passages", "4. Save index",
    ]
    assert sum(text.startswith("Completed stage") for text in quiet_logs) == 4


def test_build_search_index_embeds_and_saves_with_the_given_model(build_setup):
    pipeline.build_search_index("e:2")
    assert build_setup["embed_model"] == "e:2"
    assert build_setup["texts"] == ["one", "two"]
    assert build_setup["saved_model"] == "e:2"


def test_build_search_index_saves_the_laws_chunks_and_vectors_it_made(build_setup):
    pipeline.build_search_index("e:2")
    laws, chunks, vectors = build_setup["saved_with"]
    assert laws == build_setup["laws"]
    assert chunks == build_setup["chunks"]
    assert vectors is build_setup["vectors"]


def test_build_search_index_returns_the_saved_metadata(build_setup):
    metadata = pipeline.build_search_index("e:2")
    assert metadata == {"embedding_model": "e:2", "newest_version": "2026-11-01"}


def test_build_search_index_prints_article_counts_and_newest_version(build_setup, capsys):
    pipeline.build_search_index("e:2")
    out = capsys.readouterr().out
    assert "new_2026-11-01.pdf" in out
    assert "Newest version: 2026-11-01" in out


def test_build_search_index_stops_at_a_failed_stage(build_setup, monkeypatch, quiet_logs):
    def broken_embed(texts, embedding_model):
        raise RuntimeError("Ollama is not running")

    monkeypatch.setattr(pipeline, "embed_texts", broken_embed)
    with pytest.raises(RuntimeError, match="Ollama is not running"):
        pipeline.build_search_index("e:2")
    assert stage_names(quiet_logs)[-1] == "3. Embed passages"
    assert any(text.startswith("FAILED stage: 3. Embed passages") for text in quiet_logs)
    assert build_setup["saved_model"] is None


# search_with_settings

def test_search_with_settings_passes_every_setting_to_search(monkeypatch):
    seen = {}

    def fake_search(question, metadata, embeddings, embedding_model, **kwargs):
        seen.update(question=question, embedding_model=embedding_model, **kwargs)
        return VERSION, fake_retrieved(), ["q"]

    monkeypatch.setattr(pipeline, "search", fake_search)
    settings = make_run_settings(
        embedding_model="e:2", valid_from="2026-06-07", use_word_list=True, use_keyword_bonus=True
    )
    found = pipeline.search_with_settings("How long?", settings, METADATA, np.zeros((2, 2)))
    assert found == (VERSION, fake_retrieved(), ["q"])
    assert seen["question"] == "How long?"
    assert seen["embedding_model"] == "e:2"
    assert seen["valid_from"] == "2026-06-07"
    assert seen["use_word_list"] is True
    assert seen["use_keyword_bonus"] is True


# mark_used_passages

def test_mark_used_passages_flags_each_passage():
    marked = pipeline.mark_used_passages(fake_retrieved(), [{"chunk_id": "36-0"}])
    assert {item["chunk_id"]: item["used_in_prompt"] for item in marked} == {
        "36-0": True, "37-0": False,
    }


def test_mark_used_passages_returns_new_dicts_and_leaves_the_input_alone():
    original = fake_retrieved()
    marked = pipeline.mark_used_passages(original, [{"chunk_id": "36-0"}])
    assert "used_in_prompt" not in original[0]
    assert marked[0] is not original[0]
    assert marked[0]["article"] == "36"


# ask_question

@pytest.fixture
def ask_setup(monkeypatch):
    calls = {"search": [], "search_questions": [], "search_kwargs": [], "answer": [], "checked": [], "appended": []}

    def fake_search(question, metadata, embeddings, embedding_model, **kwargs):
        calls["search"].append(embedding_model)
        calls["search_questions"].append(question)
        calls["search_kwargs"].append(kwargs)
        return VERSION, fake_retrieved(), ["query one"]

    def recording_answer(question, retrieved, version, answer_model):
        calls["answer"].append(answer_model)
        return fake_answer(question, retrieved, version, answer_model)

    def recording_check(question, answer_result, answer_model):
        calls["checked"].append(answer_model)
        return fake_check_quotes(question, answer_result, answer_model)

    monkeypatch.setattr(pipeline, "search", fake_search)
    monkeypatch.setattr(pipeline, "extract_keyword_mappings", lambda question, model: [])
    monkeypatch.setattr(pipeline, "append_keyword_mappings", lambda mappings: [])
    monkeypatch.setattr(pipeline, "deduplicate_keyword_mapping_file", lambda: [])
    monkeypatch.setattr(
        pipeline,
        "adjust_query_for_legal_terms",
        lambda question: (question, []),
    )
    monkeypatch.setattr(pipeline, "ask_answer_model", recording_answer)
    monkeypatch.setattr(pipeline, "check_quotes", recording_check)
    monkeypatch.setattr(pipeline, "append_record", lambda record, *a, **k: calls["appended"].append(record))
    return calls


def test_ask_question_passes_chosen_models_to_search_answer_and_quote_check(ask_setup):
    settings = make_run_settings(answer_model="a:1", embedding_model="e:2")
    ask_question("How long?", settings, METADATA, np.zeros((2, 2)))
    assert ask_setup["search"] == ["e:2"]
    assert ask_setup["answer"] == ["a:1"]
    assert ask_setup["checked"] == ["a:1"]


def test_ask_question_logs_the_four_stages_in_order(ask_setup, quiet_logs):
    ask_question("How long?", make_run_settings(), METADATA, np.zeros((2, 2)))
    assert stage_names(quiet_logs) == [
        "1. Learn query mappings", "2. Search", "3. Ask the answer model",
        "4. Check quotes", "5. Save record",
    ]


def test_ask_question_logs_question_and_generated_answer(ask_setup, quiet_logs):
    ask_question("How long?", make_run_settings(), METADATA, np.zeros((2, 2)))
    assert "Question: How long?" in quiet_logs
    assert "Generated answer: Three months" in quiet_logs
    assert "Final answer: Three months [36]" in quiet_logs


def test_ask_question_skips_answer_model_below_similarity_threshold(
    ask_setup, quiet_logs, monkeypatch
):
    monkeypatch.setattr(config, "RAG_MIN_VECTOR_SIMILARITY", 0.65)
    ask_setup["answer"].clear()
    def low_similarity_search(question, metadata, embeddings, embedding_model, **kwargs):
        return (
            VERSION,
            [{"chunk_id": "36-0", "article": "36", "title": "Probation", "embedding_score": 0.64, "score": 0.64}],
            ["query"],
        )
    monkeypatch.setattr(pipeline, "search", low_similarity_search)
    monkeypatch.setattr(
        pipeline,
        "check_quotes",
        lambda question, answer_result, answer_model: {
            **answer_result,
            "quotes": [],
        },
    )

    record = ask_question("How long?", make_run_settings(), METADATA, np.zeros((2, 2)))

    assert ask_setup["answer"] == []
    assert "No relevant passage was found" in record["answer"]
    assert "Please make the question more specific" in record["answer"]
    assert record["retrieval_settings"]["low_similarity"] is True


def test_ask_question_sends_search_flags_to_search(ask_setup):
    settings = make_run_settings(
        valid_from="2026-06-07", use_word_list=True, use_keyword_bonus=True
    )
    ask_question("How long?", settings, METADATA, np.zeros((2, 2)))
    kwargs = ask_setup["search_kwargs"][0]
    assert kwargs["valid_from"] == "2026-06-07"
    assert kwargs["use_word_list"] is True
    assert kwargs["use_keyword_bonus"] is True


def test_ask_question_learns_mappings_before_search(ask_setup, monkeypatch):
    seen = []
    mappings = [{
        "original_query": "fired",
        "translated_query": "fired",
        "keyword_mapped_en": "termination of employment",
        "keyword_mapped_lt": "darbo sutarties nutraukimas",
    }]

    monkeypatch.setattr(
        pipeline,
        "extract_keyword_mappings",
        lambda question, model: seen.append((question, model)) or mappings,
    )
    monkeypatch.setattr(
        pipeline,
        "append_keyword_mappings",
        lambda extracted: seen.append(("append", extracted)) or mappings,
    )

    ask_question(
        "I was fired",
        make_run_settings(answer_model="gemma4:12b"),
        METADATA,
        np.zeros((2, 2)),
        mode="ask",
    )
    assert seen[0] == ("I was fired", "gemma4:12b")
    assert seen[1] == ("append", mappings)


def test_ask_question_searches_with_adjusted_legal_query(ask_setup, monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "extract_keyword_mappings",
        lambda question, model: [],
    )
    monkeypatch.setattr(
        pipeline,
        "adjust_query_for_legal_terms",
        lambda question: (
            "What is termination of employment?",
            [{"original_query": "fired", "keyword_mapped_en": "termination of employment"}],
        ),
    )

    ask_question(
        "What happens if I was fired?",
        make_run_settings(answer_model="gemma4:12b"),
        METADATA,
        np.zeros((2, 2)),
        mode="ask",
    )
    assert ask_setup["search_questions"] == ["What is termination of employment?"]


def test_ask_question_record_names_models_and_has_all_fields(ask_setup):
    settings = make_run_settings(answer_model="a:1", embedding_model="e:2")
    record = ask_question("How long?", settings, METADATA, np.zeros((2, 2)))
    assert record["models"] == {"answer": "a:1", "embedding": "e:2"}
    assert record["question"] == "How long?"
    assert record["language"] == "en"
    assert record["version"]["valid_from"] == "2026-11-01"
    assert record["answer"] == "Three months [36]"
    assert record["quotes"][0]["verified"] is True
    assert record["tokens"]["prompt"] == 10
    assert record["tokens"]["answer"] == 5
    assert record["prompt_chars"] == len("the prompt")
    assert record["settings"]["thinking"] is False
    assert record["answer_output"]["chars"] == len("Three months [36]")
    assert record["answer_output"]["words"] == 3
    assert record["answer_output"]["paragraph_count"] == 1
    assert record["answer_output"]["average_paragraph_chars"] == len("Three months [36]")
    assert record["answer_output"]["max_paragraph_chars"] == len("Three months [36]")
    assert record["answer_output"]["sentence_count"] == 1
    assert record["original_answer"] == "Three months [36]"
    assert record["index_created_at"] == METADATA["created_at"]
    assert "elapsed_seconds" in record
    assert "retrieval_settings" in record


def test_ask_question_marks_which_passages_were_used_in_prompt(ask_setup):
    settings = make_run_settings()
    record = ask_question("How long?", settings, METADATA, np.zeros((2, 2)))
    used = {item["chunk_id"]: item["used_in_prompt"] for item in record["retrieved"]}
    assert used == {"36-0": True, "37-0": False}


def test_ask_question_appends_the_same_record_it_returns(ask_setup):
    settings = make_run_settings(answer_model="a:1", embedding_model="e:2")
    record = ask_question("How long?", settings, METADATA, np.zeros((2, 2)))
    assert ask_setup["appended"] == [record]
    assert ask_setup["appended"][0]["models"] == {"answer": "a:1", "embedding": "e:2"}


def test_ask_question_keeps_mode_question_id_and_expected_articles(ask_setup):
    record = ask_question(
        "How long?", make_run_settings(), METADATA, np.zeros((2, 2)),
        mode="examples", question_id="q7", expected_articles=["36"],
    )
    assert record["mode"] == "examples"
    assert record["question_id"] == "q7"
    assert record["expected_articles"] == ["36"]


def test_record_has_no_embedding_instruction_for_a_model_that_does_not_use_one(ask_setup):
    settings = make_run_settings(embedding_model="bge-m3")
    record = ask_question("How long?", settings, METADATA, np.zeros((2, 2)))
    assert record["settings"]["embedding_instruction"] is None


def test_record_has_the_embedding_instruction_for_qwen3_embedding(ask_setup):
    settings = make_run_settings(embedding_model="qwen3-embedding:0.6b")
    record = ask_question("How long?", settings, METADATA, np.zeros((2, 2)))
    assert record["settings"]["embedding_instruction"] == config.EMBEDDING_INSTRUCTION


# run_examples and run_retrieval_check

QUESTIONS = [
    {"id": "q1", "language": "en", "question": "A?", "expected_articles": ["36"]},
    {"id": "q2", "language": "en", "question": "B?", "expected_articles": ["99"]},
    {"id": "q3", "language": "lt", "question": "C?", "expected_articles": ["36"]},
    {"id": "q4", "language": "lt", "question": "D?", "expected_articles": []},
]


@pytest.fixture
def examples_setup(tmp_path, monkeypatch):
    """Four example questions, a fake index, and save_results that remembers what it got."""
    examples = tmp_path / "questions.json"
    examples.write_text(json.dumps(QUESTIONS), encoding="utf-8")
    monkeypatch.setattr(config, "EXAMPLES_FILE", examples)
    monkeypatch.setattr(pipeline, "load_index", lambda model: (METADATA, np.zeros((1, 2))))
    monkeypatch.setattr(pipeline, "find_index_problems", lambda metadata: [])

    saved = {}

    def fake_save_results(name, data, logs_dir=tmp_path):
        saved["name"] = name
        saved["data"] = data
        return tmp_path / f"{name}_x.json"

    monkeypatch.setattr(pipeline, "save_results", fake_save_results)
    return saved


def test_run_retrieval_check_saves_embedding_model_and_language_totals(examples_setup, monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "search", lambda *a, **k: (VERSION, fake_retrieved(), ["q"]))

    path = run_retrieval_check(make_run_settings(embedding_model="e:2"))

    assert path == tmp_path / "retrieval_x.json"
    assert "retrieval" in examples_setup["name"]
    assert "e:2" in json.dumps(examples_setup["data"])
    totals = examples_setup["data"]["totals"]
    assert totals["en"]["questions"] == 2
    assert totals["en"]["hits"] == 1
    assert totals["lt"]["questions"] == 2
    assert totals["lt"]["answerable"] == 1
    assert totals["lt"]["hits"] == 1
    assert totals["en"]["precision_at_k"] is not None
    assert totals["en"]["recall_at_k"] is not None
    assert totals["en"]["mrr_at_k"] is not None
    assert totals["all"]["answerable"] == 3


def test_run_retrieval_check_saves_hit_in_top_k_for_every_question(examples_setup, monkeypatch):
    monkeypatch.setattr(pipeline, "search", lambda *a, **k: (VERSION, fake_retrieved(), ["q"]))
    run_retrieval_check(make_run_settings())
    rows = examples_setup["data"]["results"]
    assert [row["hit_in_top_k"] for row in rows] == [True, False, True, None]
    assert rows[0]["precision_at_k"] == 0.5
    assert rows[0]["recall_at_k"] == 1.0
    assert rows[0]["reciprocal_rank"] == 1.0
    assert rows[1]["reciprocal_rank"] is None
    assert rows[3]["precision_at_k"] is None
    assert all("hit_top_5" not in row for row in rows)


def test_run_retrieval_check_names_the_top_k_from_config(examples_setup, monkeypatch, capsys):
    monkeypatch.setattr(config, "TOP_K", 3)
    monkeypatch.setattr(pipeline, "search", lambda *a, **k: (VERSION, fake_retrieved(), ["q"]))
    run_retrieval_check(make_run_settings())
    out = capsys.readouterr().out
    assert "top 3" in out
    assert "top 5" not in out


def test_run_retrieval_check_sends_search_flags_to_search(examples_setup, monkeypatch):
    seen = []

    def fake_search(question, metadata, embeddings, embedding_model, **kwargs):
        seen.append(kwargs)
        return VERSION, fake_retrieved(), ["q"]

    monkeypatch.setattr(pipeline, "search", fake_search)
    settings = make_run_settings(valid_from="2026-06-07", use_word_list=True, use_keyword_bonus=True)
    run_retrieval_check(settings)
    assert len(seen) == len(QUESTIONS)
    for kwargs in seen:
        assert kwargs["valid_from"] == "2026-06-07"
        assert kwargs["use_word_list"] is True
        assert kwargs["use_keyword_bonus"] is True


@pytest.fixture
def fake_examples_run(monkeypatch):
    """ask_question returns a small record for every example question."""
    asked = []

    def fake_ask(question, run_settings, metadata, embeddings, mode="ask",
                 question_id=None, expected_articles=None):
        asked.append((question, mode, question_id, expected_articles))
        return {
            "question_id": question_id,
            "language": "en",
            "expected_articles": expected_articles,
            "retrieved": fake_retrieved(),
        }

    monkeypatch.setattr(pipeline, "ask_question", fake_ask)
    return asked


def test_run_examples_asks_every_question_in_examples_mode(examples_setup, fake_examples_run):
    pipeline.run_examples(make_run_settings())
    assert [item[1:] for item in fake_examples_run] == [
        ("examples", "q1", ["36"]),
        ("examples", "q2", ["99"]),
        ("examples", "q3", ["36"]),
        ("examples", "q4", []),
    ]


def test_run_examples_saves_a_file_naming_both_models(examples_setup, fake_examples_run):
    pipeline.run_examples(make_run_settings(answer_model="a:1", embedding_model="e:2"))
    assert examples_setup["name"] == "examples"
    assert examples_setup["data"]["models"] == {"answer": "a:1", "embedding": "e:2"}
    assert [row["question_id"] for row in examples_setup["data"]["results"]] == [
        "q1", "q2", "q3", "q4",
    ]


def test_run_examples_returns_the_saved_path_and_prints_it(
    examples_setup, fake_examples_run, tmp_path, capsys
):
    path = pipeline.run_examples(make_run_settings())
    assert path == tmp_path / "examples_x.json"
    assert str(path) in capsys.readouterr().out


def test_run_examples_prints_a_summary_with_a_hit_column(examples_setup, fake_examples_run, capsys):
    pipeline.run_examples(make_run_settings())
    out = capsys.readouterr().out
    assert "Summary" in out
    assert "q1" in out
    assert "yes" in out and "no" in out
