"""Search the index for the passages most similar to a question.

The baseline is plain embedding search:
  1. embed the question with the Qwen3-Embedding query instruction;
  2. score every passage in the chosen law version by cosine similarity;
  3. return the best TOP_K passages.

Two optional changes can be switched on for comparison with the baseline:
  - USE_WORD_LIST adds a few Lithuanian keywords for English legal terms;
  - USE_KEYWORD_BONUS adds a small bonus for exact word overlap.
Both are off by default.
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np

import config
from indexer import list_versions
from ollama_client import embed_query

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
    """Add Lithuanian keywords for English legal terms.

    Example: "annual leave ... employee" becomes
    "kasmetinės atostogos darbuotojas".  This is only query expansion; the
    original question is still searched as well.
    """
    lower = question.lower()
    keywords = []

    for english, lithuanian in config.ENGLISH_TO_LITHUANIAN_TERMS.items():
        pattern = rf"(?<![a-z]){re.escape(english)}(?![a-z])"
        if re.search(pattern, lower):
            keywords.append(lithuanian)

    # Remove duplicates while keeping the order.
    return " ".join(dict.fromkeys(keywords))


def query_variants(question: str, use_word_list: bool = False) -> list[str]:
    """Return the original question plus an optional Lithuanian expansion."""
    variants = [question]

    if not use_word_list:
        return variants

    expanded = lithuanian_keywords(question)
    if expanded and expanded.lower() not in question.lower():
        variants.append(expanded)

    return variants


def keyword_stems(text: str) -> set[str]:
    """Reduce words to rough stems, e.g. "nuotoliniu" and "nuotolinis" -> "nuoto"."""
    # Remove Lithuanian accents, so "vaiką" and "vaikas" both start "vaika".
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(
        character for character in text if not unicodedata.combining(character)
    )
    words = re.findall(r"[a-z]+", text)
    return {
        word[:5]
        for word in words
        if len(word) >= 4 and word not in STOPWORDS
    }


def keyword_overlap(question: str, text: str) -> float:
    """Fraction of the question's content words that also occur in the text."""
    question_stems = keyword_stems(question)
    if not question_stems:
        return 0.0

    text_stems = keyword_stems(text)
    return len(question_stems & text_stems) / len(question_stems)


def active_settings(
    use_word_list: bool | None = None,
    use_keyword_bonus: bool | None = None,
) -> dict:
    """Describe the search settings that are actually used in this run."""
    if use_word_list is None:
        use_word_list = config.USE_WORD_LIST
    if use_keyword_bonus is None:
        use_keyword_bonus = config.USE_KEYWORD_BONUS

    return {
        "baseline": not use_word_list and not use_keyword_bonus,
        "word_list": use_word_list,
        "keyword_bonus": use_keyword_bonus,
        "keyword_weight": config.KEYWORD_WEIGHT if use_keyword_bonus else 0.0,
        "top_k": config.TOP_K,
    }


def choose_version(metadata: dict, valid_from: str | None = None) -> dict:
    """Pick the version to answer from.

    Priority:
      1. the --valid-from argument,
      2. LAW_VALID_FROM in config.py,
      3. the newest version in the index.
    """
    versions = list_versions(metadata)
    wanted = valid_from or config.LAW_VALID_FROM or metadata["newest_version"]

    for version in versions:
        if version["valid_from"] == wanted:
            return version

    available = ", ".join(version["valid_from"] for version in versions)
    raise ValueError(
        f"No version valid from {wanted}. Available versions: {available}"
    )


def search(
    question: str,
    metadata: dict,
    embeddings: np.ndarray,
    valid_from: str | None = None,
    top_k: int | None = None,
    use_word_list: bool | None = None,
    use_keyword_bonus: bool | None = None,
) -> tuple[dict, list[dict], list[str]]:
    """Return the chosen version, the best passages, and the search queries."""
    top_k = top_k or config.TOP_K
    settings = active_settings(use_word_list, use_keyword_bonus)
    version = choose_version(metadata, valid_from)

    # Only compare with passages from the chosen version.  This keeps old and
    # new rules from being mixed in one answer.
    rows = [
        index
        for index, chunk in enumerate(metadata["chunks"])
        if chunk["valid_from"] == version["valid_from"]
    ]

    if not rows:
        raise RuntimeError(f"No passages found for version {version['valid_from']}.")

    queries = query_variants(question, settings["word_list"])

    # Search with each query variant and keep the best embedding score.
    embedding_scores = None
    for query in queries:
        query_vector = embed_query(query)
        variant_scores = embeddings[rows] @ query_vector
        embedding_scores = (
            variant_scores
            if embedding_scores is None
            else np.maximum(embedding_scores, variant_scores)
        )

    # Optionally add a small bonus for words that actually occur in the
    # passage.  With the baseline this array is all zeros.
    if settings["keyword_bonus"]:
        keyword_scores = np.array(
            [
                max(
                    keyword_overlap(query, metadata["chunks"][row]["text"])
                    for query in queries
                )
                for row in rows
            ]
        )
    else:
        keyword_scores = np.zeros(len(rows))

    final_scores = embedding_scores + config.KEYWORD_WEIGHT * keyword_scores

    best = np.argsort(final_scores)[::-1][:top_k]

    results = []
    for rank, position in enumerate(best, start=1):
        row = rows[position]
        chunk = metadata["chunks"][row]
        results.append(
            {
                "rank": rank,
                "score": float(final_scores[position]),
                "embedding_score": float(embedding_scores[position]),
                "keyword_score": float(keyword_scores[position]),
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

    return version, results, queries
