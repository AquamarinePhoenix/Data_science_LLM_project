import numpy as np
import pytest

from raglib import config, search as search_module
from raglib.search import (
    choose_version,
    lexical_components,
    query_variants,
    retrieval_is_low_confidence,
    search,
    search_settings,
)

RESULT_KEYS = {
    "rank", "score", "embedding_score", "lexical_score", "frequency_score",
    "distance_score", "chunk_id", "article", "cross_encoder_score", "title",
    "chunk_index", "chunk_count", "source_file", "valid_from", "valid_to", "text",
}


def make_chunk(chunk_id, number, text, valid_from, valid_to):
    return {
        "chunk_id": chunk_id,
        "article_number": number,
        "title": f"Title {number}",
        "text": f"{number} straipsnis. Title {number}\n{text}",
        "chunk_index": 1,
        "chunk_count": 1,
        "source_file": f"law_{valid_from}.docx",
        "valid_from": valid_from,
        "valid_to": valid_to,
    }


@pytest.fixture
def index():
    # Two versions; new = 2026-06-07 (3 passages), old = 2025-01-01 (2 passages).
    chunks = [
        make_chunk("new-1", "1", "darbuotojas gauna kasmetines atostogas", "2026-06-07", None),
        make_chunk("new-2", "2", "visai kitas dalykas apie pavojus", "2026-06-07", None),
        make_chunk("new-3", "3", "dar viena taisykle", "2026-06-07", None),
        make_chunk("old-1", "1", "senos taisykles apie atostogas", "2025-01-01", "2026-06-06"),
        make_chunk("old-2", "2", "senos taisykles apie pavojus", "2025-01-01", "2026-06-06"),
    ]
    metadata = {
        "newest_version": "2026-06-07",
        "files": [
            {"name": "law_2026-06-07.docx", "valid_from": "2026-06-07", "valid_to": None},
            {"name": "law_2025-01-01.docx", "valid_from": "2025-01-01", "valid_to": "2026-06-06"},
        ],
        "chunks": chunks,
    }
    vectors = np.array(
        [[1, 0, 0], [0, 1, 0], [0.6, 0.8, 0], [0, 0, 1], [0.8, 0, 0.6]], dtype=float
    )
    embeddings = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return metadata, embeddings


@pytest.fixture
def fake_embed(monkeypatch):
    calls = []
    state = {"vector": np.array([1.0, 0.0, 0.0])}

    def embed_question(question, embedding_model):
        calls.append((question, embedding_model))
        return state["vector"]

    monkeypatch.setattr(search_module, "embed_question", embed_question)
    monkeypatch.setattr(search_module, "mapped_terms_for_query", lambda question: [])
    monkeypatch.setattr(search_module, "rerank_results", lambda question, candidates: candidates)
    return calls, state


def test_baseline_uses_one_query_and_zero_lexical_scores(index, fake_embed):
    metadata, embeddings = index
    calls, _ = fake_embed
    _, results, queries = search("What is annual leave?", metadata, embeddings, "m")
    assert queries == ["What is annual leave?"]
    assert len(calls) == 1
    assert all(r["lexical_score"] == 0 for r in results)
    assert all(r["frequency_score"] == 0 for r in results)
    assert all(r["distance_score"] == 0 for r in results)


def test_only_passages_of_the_chosen_version_are_returned(index, fake_embed):
    metadata, embeddings = index
    version, results, _ = search("q", metadata, embeddings, "m", valid_from="2025-01-01", top_k=10)
    assert version["valid_from"] == "2025-01-01"
    assert {r["chunk_id"] for r in results} == {"old-1", "old-2"}


def test_newest_version_is_used_by_default(index, fake_embed):
    metadata, embeddings = index
    version, results, _ = search("q", metadata, embeddings, "m", top_k=10)
    assert version["valid_from"] == "2026-06-07"
    assert {r["valid_from"] for r in results} == {"2026-06-07"}


def test_valid_from_picks_an_older_version(index):
    metadata, _ = index
    assert choose_version(metadata, "2025-01-01")["valid_from"] == "2025-01-01"


def test_no_date_chooses_the_newest_version_even_if_config_has_a_default(index, monkeypatch):
    # the config default is filled in by pipeline.make_run_settings, not by choose_version
    metadata, _ = index
    monkeypatch.setattr(config, "LAW_VALID_FROM", "2025-01-01")
    assert choose_version(metadata, None)["valid_from"] == "2026-06-07"


def test_unknown_version_raises_and_lists_available_versions(index):
    metadata, _ = index
    with pytest.raises(ValueError) as error:
        choose_version(metadata, "1999-01-01")
    assert "2026-06-07" in str(error.value)
    assert "2025-01-01" in str(error.value)


def test_results_are_sorted_by_score_best_first(index, fake_embed):
    metadata, embeddings = index
    _, results, _ = search("q", metadata, embeddings, "m", top_k=3)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert [r["rank"] for r in results] == [1, 2, 3]
    assert results[0]["chunk_id"] == "new-1"


def test_results_are_at_most_top_k(index, fake_embed):
    metadata, embeddings = index
    _, results, _ = search("q", metadata, embeddings, "m", top_k=2)
    assert len(results) == 2


def test_each_result_has_all_expected_keys(index, fake_embed):
    metadata, embeddings = index
    _, results, _ = search("q", metadata, embeddings, "m")
    assert set(results[0]) == RESULT_KEYS
    assert results[0]["article"] == "1"
    assert results[0]["title"] == "Title 1"


def test_embed_question_receives_the_given_embedding_model(index, fake_embed):
    metadata, embeddings = index
    calls, _ = fake_embed
    search("my question", metadata, embeddings, "bge-m3")
    assert calls == [("my question", "bge-m3")]


def test_word_list_adds_a_lithuanian_query_for_annual_leave(index, fake_embed):
    metadata, embeddings = index
    calls, _ = fake_embed
    question = "How many days of annual leave do I get?"
    _, _, queries = search("How many days of annual leave do I get?", metadata, embeddings, "m", use_word_list=True)
    assert len(queries) == 2
    assert queries[0] == question
    assert "kasmetinės atostogos" in queries[1]
    assert len(calls) == 2


def test_query_variants_is_single_query_when_word_list_is_off(monkeypatch):
    monkeypatch.setattr(search_module, "mapped_terms_for_query", lambda question: [])
    assert query_variants("annual leave", use_word_list=False) == ["annual leave"]


def test_lexical_bonus_raises_score_of_passage_sharing_words(index, fake_embed):
    metadata, embeddings = index
    _, state = fake_embed
    state["vector"] = np.array([0.0, 1.0, 0.0])
    question = "darbuotojas kasmetines atostogas"
    _, plain, _ = search(question, metadata, embeddings, "m", top_k=3)
    _, bonus, _ = search(question, metadata, embeddings, "m", top_k=3, use_keyword_bonus=True)
    plain_score = next(r for r in plain if r["chunk_id"] == "new-1")["score"]
    bonus_row = next(r for r in bonus if r["chunk_id"] == "new-1")
    assert bonus_row["lexical_score"] > 0
    assert bonus_row["score"] > plain_score
    assert bonus_row["score"] == pytest.approx(
        bonus_row["embedding_score"] + config.KEYWORD_WEIGHT * bonus_row["lexical_score"]
    )


def test_lexical_frequency_and_nearest_keyword_distance():
    frequency, distance = lexical_components(
        "alpha beta",
        "alpha the beta beta alpha",
    )
    expected_frequency = (
        np.log1p(2) / np.log1p(4) + np.log1p(2) / np.log1p(4)
    ) / 2
    assert frequency == pytest.approx(expected_frequency)
    assert distance == pytest.approx(0.5)


def test_lexical_distance_is_zero_without_a_keyword_pair():
    frequency, distance = lexical_components("alpha", "alpha alpha")
    assert frequency == pytest.approx(1.0)
    assert distance == 0.0


def test_lexical_scores_are_zero_when_no_query_keyword_occurs():
    assert lexical_components("alpha beta", "nothing relevant") == (0.0, 0.0)


def test_lexical_gamma_blends_frequency_and_distance(index, monkeypatch):
    monkeypatch.setattr(config, "LEXICAL_GAMMA", 0.25)
    metadata, _ = index
    metadata["chunks"][0]["text"] = "alpha alpha beta"
    lexical, frequency, distance = search_module.lexical_scores_for(
        ["alpha beta"], metadata, [0], use_keyword_bonus=True
    )
    assert lexical[0] == pytest.approx(
        frequency[0] * 0.25 + distance[0] * 0.75
    )


def test_baseline_is_true_only_when_both_options_are_off():
    assert search_settings(False, False)["baseline"] is True


def test_retrieval_is_low_confidence_below_configured_threshold(monkeypatch):
    monkeypatch.setattr(config, "RAG_MIN_VECTOR_SIMILARITY", 0.60)
    assert retrieval_is_low_confidence([{"embedding_score": 0.59}]) is True
    assert retrieval_is_low_confidence([{"embedding_score": 0.60}]) is False
    assert retrieval_is_low_confidence([{"embedding_score": 0.72}]) is False


def test_cross_encoder_can_rerank_and_is_default_enabled(index, fake_embed, monkeypatch):
    calls = []

    def fake_rerank(question, candidates):
        calls.append((question, len(candidates)))
        reranked = list(reversed(candidates))
        for rank, item in enumerate(reranked, start=1):
            item["rank"] = rank
            item["score"] = 0.9 - rank * 0.01
            item["cross_encoder_score"] = item["score"]
        return reranked

    monkeypatch.setattr(search_module, "rerank_results", fake_rerank)
    monkeypatch.setattr(config, "USE_CROSS_ENCODER", True)
    metadata, embeddings = index
    _, results, _ = search("q", metadata, embeddings, "m", top_k=2)
    assert calls == [("q", 3)]
    assert results[0]["cross_encoder_score"] is not None


def test_cross_encoder_can_be_disabled(index, fake_embed, monkeypatch):
    def should_not_run(question, candidates):
        raise AssertionError("reranker should be disabled")

    monkeypatch.setattr(search_module, "rerank_results", should_not_run)
    metadata, embeddings = index
    _, results, _ = search(
        "q",
        metadata,
        embeddings,
        "m",
        top_k=2,
        use_cross_encoder=False,
    )
    assert len(results) == 2
    assert all(item["cross_encoder_score"] is None for item in results)
    assert search_settings(True, False)["baseline"] is False
    assert search_settings(False, True)["baseline"] is False
    assert search_settings(True, True)["baseline"] is False


def test_word_list_has_no_car_entries():
    terms = config.ENGLISH_TO_LITHUANIAN_TERMS
    assert "car" not in terms
    assert "car tax" not in terms
