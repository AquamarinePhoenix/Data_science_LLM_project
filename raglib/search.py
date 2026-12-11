"""Find the passages of one law version that match a question best."""

from __future__ import annotations

import re
import unicodedata
from itertools import combinations
from math import log1p

import numpy as np

from raglib import config
from raglib.keyword_mapping import mapped_terms_for_query
from raglib.ollama_client import embed_question
from raglib.cross_encoder import rerank_results

MIN_STEM_WORD_LENGTH = 4
STEM_LENGTH = 5

# Very common words that should not count as keyword matches.
STOPWORDS = {
    "ar", "ir", "jei", "iki", "yra", "kad", "su", "is", "ne", "o", "bei",
    "uz", "per", "po", "nuo", "del", "kaip", "kuris", "kuri", "kurie",
    "kurios", "privalo", "gali", "turi", "taip", "pat", "apie", "tik",
    "dar", "jau", "bus", "buvo", "i",
    "the", "a", "an", "of", "for", "to", "in", "on", "at", "by", "with",
    "and", "or", "what", "how", "many", "much", "is", "are", "does", "do",
    "can", "must",
}


def lithuanian_keywords(question: str) -> str:
    """Lithuanian words for the English legal terms found in the question."""
    lower_question = question.lower()
    keywords = []

    for english, lithuanian in config.ENGLISH_TO_LITHUANIAN_TERMS.items():
        # Whole words only: "leave" must not match inside "leaves" or "cleave".
        pattern = rf"(?<![a-z]){re.escape(english)}(?![a-z])"
        found = re.search(pattern, lower_question)
        if found and lithuanian not in keywords:
            keywords.append(lithuanian)

    return " ".join(keywords)


def query_variants(question: str, use_word_list: bool = False) -> list[str]:
    """The question plus configured keyword and optional English-term expansions."""
    variants = [question]
    for mapped_term in mapped_terms_for_query(question):
        if mapped_term.casefold() not in question.casefold():
            variants.append(mapped_term)

    if use_word_list:
        expanded = lithuanian_keywords(question)
        if expanded and expanded.lower() not in question.lower():
            variants.append(expanded)
    return variants


def keyword_stems(text: str) -> set[str]:
    """Rough word stems, so "nuotoliniu" and "nuotolinis" both become "nuoto"."""
    return set(_keyword_positions(text))


def _normalized_words(text: str) -> list[str]:
    """Lowercase words with accents removed, preserving their token order."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(
        character
        for character in decomposed
        if not unicodedata.combining(character)
    )
    return re.findall(r"[a-z]+", without_accents)


def _keyword_positions(text: str) -> dict[str, list[int]]:
    """Positions of eligible, five-character word stems in the original token stream."""
    positions: dict[str, list[int]] = {}
    for token_index, word in enumerate(_normalized_words(text)):
        if len(word) < MIN_STEM_WORD_LENGTH or word in STOPWORDS:
            continue
        stem = word[:STEM_LENGTH]
        positions.setdefault(stem, []).append(token_index)
    return positions


def lexical_components(question: str, text: str) -> tuple[float, float]:
    """Return log-normalized frequency and inverse average keyword distance."""
    question_stems = keyword_stems(question)
    if not question_stems:
        return 0.0, 0.0

    positions = _keyword_positions(text)
    frequencies = {
        stem: len(positions.get(stem, []))
        for stem in question_stems
    }
    all_frequency = sum(frequencies.values())
    if all_frequency == 0:
        return 0.0, 0.0

    frequency_score = sum(
        log1p(frequency) / log1p(all_frequency)
        for frequency in frequencies.values()
    ) / len(question_stems)

    pair_distances = []
    for first, second in combinations(sorted(question_stems), 2):
        first_positions = positions.get(first, [])
        second_positions = positions.get(second, [])
        if not first_positions or not second_positions:
            continue
        pair_distances.append(
            min(
                abs(first_position - second_position)
                for first_position in first_positions
                for second_position in second_positions
            )
        )

    if not pair_distances:
        return frequency_score, 0.0

    average_distance = sum(pair_distances) / len(pair_distances)
    distance_score = 1.0 / (1.0 + average_distance)
    return frequency_score, distance_score


def search_settings(
    use_word_list: bool,
    use_keyword_bonus: bool,
    use_cross_encoder: bool | None = None,
) -> dict:
    """The search settings of this run, for the log."""
    if use_cross_encoder is None:
        use_cross_encoder = config.USE_CROSS_ENCODER
    return {
        "baseline": not use_word_list and not use_keyword_bonus,
        "word_list": use_word_list,
        "keyword_bonus": use_keyword_bonus,
        "keyword_weight": config.KEYWORD_WEIGHT if use_keyword_bonus else 0.0,
        "lexical_gamma": config.LEXICAL_GAMMA,
        "top_k": config.TOP_K,
        "min_vector_similarity": config.RAG_MIN_VECTOR_SIMILARITY,
        "cross_encoder": use_cross_encoder,
        "cross_encoder_model": config.CROSS_ENCODER_MODEL,
        "cross_encoder_candidates": config.CROSS_ENCODER_CANDIDATES,
    }


def top_embedding_similarity(retrieved: list[dict]) -> float:
    """Highest cosine similarity among the retrieved passages."""
    if not retrieved:
        return -1.0
    return max(
        float(item.get("embedding_score", item.get("score", -1.0)))
        for item in retrieved
    )


def retrieval_is_low_confidence(retrieved: list[dict]) -> bool:
    """True when no retrieved passage reaches the configured similarity threshold."""
    return top_embedding_similarity(retrieved) < config.RAG_MIN_VECTOR_SIMILARITY


def choose_version(metadata: dict, valid_from: str | None) -> dict:
    """The version valid from `valid_from`, or the newest version when it is None."""
    wanted = valid_from or metadata["newest_version"]

    for version in metadata["files"]:
        if version["valid_from"] == wanted:
            return version

    available = ", ".join(version["valid_from"] for version in metadata["files"])
    raise ValueError(f"There is no version valid from {wanted}. The index has: {available}")


def rows_of_version(metadata: dict, version: dict) -> list[int]:
    """Row numbers of the passages that belong to this version."""
    rows = []
    for row, chunk in enumerate(metadata["chunks"]):
        if chunk["valid_from"] == version["valid_from"]:
            rows.append(row)

    if not rows:
        raise RuntimeError(f"The index has no passages for version {version['valid_from']}.")
    return rows


def embedding_scores_for(
    queries: list[str], embeddings: np.ndarray, rows: list[int], embedding_model: str
) -> np.ndarray:
    """Cosine score per passage; with several queries the best score counts."""
    best_scores = None
    for query in queries:
        query_vector = embed_question(query, embedding_model)
        query_scores = embeddings[rows] @ query_vector
        if best_scores is None:
            best_scores = query_scores
        else:
            best_scores = np.maximum(best_scores, query_scores)
    return best_scores


def lexical_scores_for(
    queries: list[str], metadata: dict, rows: list[int], use_keyword_bonus: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combined lexical, frequency, and distance scores for each passage."""
    if not use_keyword_bonus:
        zeros = np.zeros(len(rows))
        return zeros, zeros.copy(), zeros.copy()

    lexical_scores = []
    frequency_scores = []
    distance_scores = []
    for row in rows:
        text = metadata["chunks"][row]["text"]
        best_score = -1.0
        best_frequency = 0.0
        best_distance = 0.0
        for query in queries:
            frequency, distance = lexical_components(query, text)
            score = (
                frequency * config.LEXICAL_GAMMA
                + distance * (1.0 - config.LEXICAL_GAMMA)
            )
            if score > best_score:
                best_score = score
                best_frequency = frequency
                best_distance = distance
        lexical_scores.append(best_score)
        frequency_scores.append(best_frequency)
        distance_scores.append(best_distance)
    return (
        np.array(lexical_scores),
        np.array(frequency_scores),
        np.array(distance_scores),
    )


def best_results(
    metadata: dict,
    rows: list[int],
    embedding_scores: np.ndarray,
    lexical_scores: np.ndarray,
    frequency_scores: np.ndarray,
    distance_scores: np.ndarray,
    top_k: int,
) -> list[dict]:
    """The top_k passages, best first."""
    final_scores = embedding_scores + config.KEYWORD_WEIGHT * lexical_scores
    positions_best_last = np.argsort(final_scores)
    positions_best_first = positions_best_last[::-1]
    best_positions = positions_best_first[:top_k]

    results = []
    for rank, position in enumerate(best_positions, start=1):
        chunk = metadata["chunks"][rows[position]]
        results.append(
            {
                "rank": rank,
                "score": float(final_scores[position]),
                "embedding_score": float(embedding_scores[position]),
                "lexical_score": float(lexical_scores[position]),
                "frequency_score": float(frequency_scores[position]),
                "distance_score": float(distance_scores[position]),
                "cross_encoder_score": None,
                "chunk_id": chunk["chunk_id"],
                "article": chunk["article_number"],
                "title": chunk["title"],
                "chunk_index": chunk["chunk_index"],
                "chunk_count": chunk["chunk_count"],
                "source_file": chunk["source_file"],
                "valid_from": chunk["valid_from"],
                "valid_to": chunk["valid_to"],
                "text": chunk["text"],
            }
        )
    return results


def search(
    question: str,
    metadata: dict,
    embeddings: np.ndarray,
    embedding_model: str,
    valid_from: str | None = None,
    top_k: int | None = None,
    use_word_list: bool = False,
    use_keyword_bonus: bool = False,
    use_cross_encoder: bool | None = None,
) -> tuple[dict, list[dict], list[str]]:
    """Return the chosen version, the best passages and the queries searched."""
    top_k = top_k or config.TOP_K
    if use_cross_encoder is None:
        use_cross_encoder = config.USE_CROSS_ENCODER
    version, candidates, queries = primary_search(
        question,
        metadata,
        embeddings,
        embedding_model,
        valid_from=valid_from,
        top_k=top_k,
        use_word_list=use_word_list,
        use_keyword_bonus=use_keyword_bonus,
        use_cross_encoder=use_cross_encoder,
    )
    if use_cross_encoder:
        candidates = rerank_results(question, candidates)
    results = candidates[:top_k]
    return version, results, queries


def primary_search(
    question: str,
    metadata: dict,
    embeddings: np.ndarray,
    embedding_model: str,
    valid_from: str | None = None,
    top_k: int | None = None,
    use_word_list: bool = False,
    use_keyword_bonus: bool = False,
    use_cross_encoder: bool | None = None,
) -> tuple[dict, list[dict], list[str]]:
    """Score passages by embeddings and optional lexical relevance before reranking."""
    top_k = top_k or config.TOP_K
    if use_cross_encoder is None:
        use_cross_encoder = config.USE_CROSS_ENCODER
    version = choose_version(metadata, valid_from)
    # Only this version's passages are scored, so old and new rules are never mixed.
    rows = rows_of_version(metadata, version)
    queries = query_variants(question, use_word_list)

    embedding_scores = embedding_scores_for(queries, embeddings, rows, embedding_model)
    lexical_scores, frequency_scores, distance_scores = lexical_scores_for(
        queries, metadata, rows, use_keyword_bonus
    )
    candidate_count = (
        config.CROSS_ENCODER_CANDIDATES
        if use_cross_encoder
        else top_k
    )
    candidate_count = min(candidate_count, len(rows))
    candidates = best_results(
        metadata,
        rows,
        embedding_scores,
        lexical_scores,
        frequency_scores,
        distance_scores,
        candidate_count,
    )
    return version, candidates, queries
