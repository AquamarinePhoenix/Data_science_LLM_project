from __future__ import annotations

import json
from unittest.mock import patch

from raglib.keyword_mapping import (
    append_keyword_mapping,
    load_keyword_mappings,
    mapped_terms_for_query,
    extract_keyword_mappings,
    parse_mapping_response,
    extract_keyword_mappings_parallel,
    append_keyword_mappings,
    deduplicate_keyword_mappings,
    deduplicate_keyword_mapping_file,
    adjust_query_for_legal_terms,
)


def test_append_keyword_mapping_creates_json_rows(tmp_path):
    path = tmp_path / "keyword_mapping.json"

    added = append_keyword_mapping(
        "fired",
        "fired",
        "termination of employment",
        "darbo sutarties nutraukimas",
        path,
    )

    assert added is True
    assert json.loads(path.read_text(encoding="utf-8")) == [
        {
            "original_query": "fired",
            "translated_query": "fired",
            "keyword_mapped_en": "termination of employment",
            "keyword_mapped_lt": "darbo sutarties nutraukimas",
        }
    ]


def test_append_keyword_mapping_rejects_duplicate_case_insensitively(tmp_path):
    path = tmp_path / "keyword_mapping.json"
    append_keyword_mapping("Fired", "Fired", "Termination", "Nutraukimas", path)

    assert append_keyword_mapping("fired", "fired", "termination", "nutraukimas", path) is False
    assert len(load_keyword_mappings(path)) == 1


def test_mapped_terms_are_found_inside_query(tmp_path):
    path = tmp_path / "keyword_mapping.json"
    append_keyword_mapping(
        "fired",
        "fired",
        "termination of employment",
        "darbo sutarties nutraukimas",
        path,
    )

    terms = mapped_terms_for_query(
        "What happens if I was fired without notice?",
        path,
    )

    assert "termination of employment" in terms
    assert "darbo sutarties nutraukimas" in terms


def test_load_keyword_mappings_rejects_missing_columns(tmp_path):
    path = tmp_path / "keyword_mapping.json"
    path.write_text('[{"original_query": "fired"}]', encoding="utf-8")

    try:
        load_keyword_mappings(path)
        assert False, "missing mapped column should raise"
    except ValueError as error:
        assert "keyword_mapped_en" in str(error)


def test_parse_mapping_response_accepts_fenced_json():
    mappings = parse_mapping_response(
        '```json\n[{"original_query":"fired","translated_query":"fired","keyword_mapped_en":"termination of employment","keyword_mapped_lt":"darbo sutarties nutraukimas"}]\n```'
    )
    assert mappings == [
        {
            "original_query": "fired",
            "translated_query": "fired",
            "keyword_mapped_en": "termination of employment",
            "keyword_mapped_lt": "darbo sutarties nutraukimas",
        }
    ]


def test_extract_keyword_mappings_uses_answer_model():
    with patch(
        "raglib.keyword_mapping.generate",
        return_value={
            "response": '[{"original_query":"fired","translated_query":"fired","keyword_mapped_en":"termination of employment","keyword_mapped_lt":"darbo sutarties nutraukimas"}]'
        },
    ) as fake_generate:
        mappings = extract_keyword_mappings(
            "I was fired",
            "gemma4:12b",
        )

    assert mappings[0]["keyword_mapped_en"] == "termination of employment"
    assert fake_generate.call_args.args[2] == "gemma4:12b"


def test_extract_keyword_mappings_parallel_runs_up_to_four_workers():
    seen = []

    def fake_extract(text, model):
        seen.append((text, model))
        return [{
            "original_query": text,
            "translated_query": text,
            "keyword_mapped_en": "legal term",
            "keyword_mapped_lt": "teisinė sąvoka",
        }]

    with patch(
        "raglib.keyword_mapping.extract_keyword_mappings",
        side_effect=fake_extract,
    ):
        mappings = extract_keyword_mappings_parallel(
            ["one", "two", "three", "four", "five"],
            "gemma4:12b",
            max_workers=4,
        )

    assert sorted(text for text, _ in seen) == ["five", "four", "one", "three", "two"]
    assert len(mappings) == 5


def test_extract_keyword_mappings_parallel_reports_live_worker_progress():
    events = []

    def fake_extract(text, model):
        return [{
            "original_query": text,
            "translated_query": text,
            "keyword_mapped_en": "legal term",
            "keyword_mapped_lt": "teisinė sąvoka",
        }]

    with patch(
        "raglib.keyword_mapping.extract_keyword_mappings",
        side_effect=fake_extract,
    ):
        extract_keyword_mappings_parallel(
            ["one", "two", "three"],
            "gemma4:12b",
            max_workers=2,
            progress=lambda status, worker, index, count:
                events.append((status, worker, index, count)),
        )

    started = [event for event in events if event[0] == "started"]
    finished = [event for event in events if event[0] == "finished"]
    assert len(started) == 3
    assert len(finished) == 3
    assert {event[1] for event in started} <= {1, 2}


def test_append_keyword_mappings_writes_rows_once_and_deduplicates(tmp_path):
    path = tmp_path / "keyword_mapping.json"
    mappings = [
        {"original_query": "fired", "translated_query": "fired", "keyword_mapped_en": "termination", "keyword_mapped_lt": "nutraukimas"},
        {"original_query": "Fired", "translated_query": "Fired", "keyword_mapped_en": "termination", "keyword_mapped_lt": "nutraukimas"},
        {"original_query": "quit", "translated_query": "quit", "keyword_mapped_en": "resignation", "keyword_mapped_lt": "atsistatydinimas"},
    ]

    added = append_keyword_mappings(mappings, path)

    assert added == [
        {"original_query": "fired", "translated_query": "fired", "keyword_mapped_en": "termination", "keyword_mapped_lt": "nutraukimas"},
        {"original_query": "quit", "translated_query": "quit", "keyword_mapped_en": "resignation", "keyword_mapped_lt": "atsistatydinimas"},
    ]
    assert len(load_keyword_mappings(path)) == 2


def test_deduplicate_keyword_mappings_keeps_lowest_position_row():
    mappings = [
        {
            "original_query": "fired",
            "translated_query": "fired",
            "keyword_mapped_en": "new termination",
            "keyword_mapped_lt": "naujas nutraukimas",
        },
        {
            "original_query": "Fired",
            "translated_query": "Fired",
            "keyword_mapped_en": "old termination",
            "keyword_mapped_lt": "senas nutraukimas",
        },
    ]

    kept, removed = deduplicate_keyword_mappings(mappings)

    assert kept == [mappings[0]]
    assert removed == [mappings[1]]


def test_deduplicate_keyword_mapping_file_saves_and_reports_duplicates(tmp_path):
    path = tmp_path / "keyword_mapping.json"
    json.dump(
        [
            {
                "original_query": "fired",
                "translated_query": "fired",
                "keyword_mapped_en": "new termination",
                "keyword_mapped_lt": "naujas nutraukimas",
            },
            {
                "original_query": "Fired",
                "translated_query": "Fired",
                "keyword_mapped_en": "old termination",
                "keyword_mapped_lt": "senas nutraukimas",
            },
        ],
        path.open("w", encoding="utf-8"),
        ensure_ascii=False,
        indent=2,
    )

    removed = deduplicate_keyword_mapping_file(path)

    assert len(removed) == 1
    assert len(load_keyword_mappings(path)) == 1


def test_adjust_query_replaces_english_keyword_with_english_legal_term(tmp_path):
    path = tmp_path / "keyword_mapping.json"
    append_keyword_mappings(
        [{
            "original_query": "fired",
            "translated_query": "fired",
            "keyword_mapped_en": "termination of employment",
            "keyword_mapped_lt": "darbo sutarties nutraukimas",
        }],
        path,
    )

    adjusted, matched = adjust_query_for_legal_terms(
        "What happens if I am fired?",
        path,
        language="en",
    )

    assert adjusted == "What happens if I am termination of employment?"
    assert matched[0]["original_query"] == "fired"


def test_adjust_query_replaces_lithuanian_keyword_with_lithuanian_legal_term(tmp_path):
    path = tmp_path / "keyword_mapping.json"
    append_keyword_mappings(
        [{
            "original_query": "atleistas",
            "translated_query": "fired",
            "keyword_mapped_en": "termination of employment",
            "keyword_mapped_lt": "darbo sutarties nutraukimas",
        }],
        path,
    )

    adjusted, matched = adjust_query_for_legal_terms(
        "Ar aš buvau atleistas?",
        path,
        language="lt",
    )

    assert adjusted == "Ar aš buvau darbo sutarties nutraukimas?"
    assert matched[0]["original_query"] == "atleistas"
