from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from collections.abc import Callable

from raglib import config
from raglib.ollama_client import generate

COLUMNS = (
    "original_query",
    "translated_query",
    "keyword_mapped_en",
    "keyword_mapped_lt",
)
MAPPING_SYSTEM_PROMPT = """\
You extract keyword mappings for a Lithuanian Labour Code search system.

Given text, translate it to English if it is Lithuanian. If it is already
English, copy it unchanged. Identify colloquial, informal or everyday phrases
that correspond to English and Lithuanian labour-law legal terms.
Do not invent legal concepts or facts.

Return only a JSON array of objects. Each object must have exactly:
- "original_query": the exact source text or exact phrase found in it
- "translated_query": the English translation, or the exact source if already English
- "keyword_mapped_en": the formal English labour-law/legal term
- "keyword_mapped_lt": the Lithuanian translation of keyword_mapped_en

If no useful mappings are found, return [].
"""


def parse_mapping_response(response: str) -> list[dict]:
    text = response.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = [line for line in lines if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()

    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end < start:
        raise ValueError("The mapping model did not return a JSON array.")

    parsed = json.loads(text[start:end + 1])
    if not isinstance(parsed, list):
        raise ValueError("The mapping model did not return a JSON array.")

    mappings = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        original = str(item.get("original_query", "")).strip()
        translated = str(item.get("translated_query", "")).strip()
        mapped_en = str(item.get("keyword_mapped_en", "")).strip()
        mapped_lt = str(item.get("keyword_mapped_lt", "")).strip()
        if original and translated and mapped_en and mapped_lt:
            mappings.insert(
                0,
                {
                    "original_query": original,
                    "translated_query": translated,
                    "keyword_mapped_en": mapped_en,
                    "keyword_mapped_lt": mapped_lt,
                }
            )
    return mappings


def extract_keyword_mappings(
    text: str,
    answer_model: str,
) -> list[dict]:
    prompt = (
        "Analyze this user text and return the keyword mappings:\n\n"
        f"{text.strip()}"
    )
    response = generate(prompt, MAPPING_SYSTEM_PROMPT, answer_model)
    raw_answer = response.get("response") or ""
    if "<think" in raw_answer.lower():
        from raglib.answer import strip_thinking
        raw_answer = strip_thinking(raw_answer)
    return parse_mapping_response(raw_answer)


def extract_keyword_mappings_parallel(
    texts: list[str],
    answer_model: str,
    max_workers: int = 4,
    progress: Callable[[str, int, int, int], None] | None = None,
) -> list[dict]:
    """Extract mappings concurrently, keeping each successful model result."""
    if not texts:
        return []

    if max_workers < 1:
        raise ValueError("max_workers must be at least 1.")

    worker_count = min(max_workers, len(texts))
    available_workers = list(range(1, worker_count + 1))
    worker_lock = Lock()

    def run_one(index: int, text: str) -> list[dict]:
        with worker_lock:
            worker_id = available_workers.pop(0)
        if progress:
            progress("started", worker_id, index + 1, len(texts))
        try:
            result = extract_keyword_mappings(text, answer_model)
            if progress:
                progress("finished", worker_id, index + 1, len(texts))
            return result
        except Exception:
            if progress:
                progress("failed", worker_id, index + 1, len(texts))
            raise
        finally:
            with worker_lock:
                available_workers.insert(0, worker_id)

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = {
            executor.submit(run_one, index, text): index
            for index, text in enumerate(texts)
        }
        results: list[list[dict] | None] = [None] * len(texts)
        for future in as_completed(futures):
            index = futures[future]
            results[index] = future.result()

    mappings = []
    for result in results:
        if result:
            mappings.extend(result)
    return mappings


def load_keyword_mappings(path: Path | None = None) -> list[dict]:
    mapping_file = path or config.KEYWORD_MAPPING_FILE
    if not mapping_file.exists():
        return []

    with mapping_file.open(encoding="utf-8") as file:
        mappings = json.load(file)
    if not isinstance(mappings, list):
        raise ValueError(f"{mapping_file} must contain a JSON list.")

    result = []
    for mapping in mappings:
        if not isinstance(mapping, dict):
            raise ValueError(f"{mapping_file} contains a row that is not a JSON object.")
        original = str(mapping.get("original_query", "")).strip()
        translated = str(mapping.get("translated_query", "")).strip()
        mapped_en = str(mapping.get("keyword_mapped_en", "")).strip()
        mapped_lt = str(mapping.get("keyword_mapped_lt", "")).strip()
        if not original or not translated or not mapped_en or not mapped_lt:
            raise ValueError(
                f"{mapping_file} rows must include non-empty "
                f"{', '.join(COLUMNS)}."
            )
        result.append({
            "original_query": original,
            "translated_query": translated,
            "keyword_mapped_en": mapped_en,
            "keyword_mapped_lt": mapped_lt,
        })
    return result


def save_keyword_mappings(mappings: list[dict], path: Path | None = None) -> None:
    mapping_file = path or config.KEYWORD_MAPPING_FILE
    mapping_file.parent.mkdir(parents=True, exist_ok=True)
    with mapping_file.open("w", encoding="utf-8") as file:
        json.dump(mappings, file, ensure_ascii=False, indent=2)
        file.write("\n")


def append_keyword_mapping(
    original_query: str,
    translated_query: str,
    keyword_mapped_en: str,
    keyword_mapped_lt: str,
    path: Path | None = None,
) -> bool:
    original = original_query.strip()
    translated = translated_query.strip()
    mapped_en = keyword_mapped_en.strip()
    mapped_lt = keyword_mapped_lt.strip()
    if not all((original, translated, mapped_en, mapped_lt)):
        raise ValueError(
            "original_query, translated_query, keyword_mapped_en and "
            "keyword_mapped_lt are required."
        )

    mappings = load_keyword_mappings(path)
    for mapping in mappings:
        if (
            mapping["original_query"].casefold() == original.casefold()
            and mapping["keyword_mapped_en"].casefold() == mapped_en.casefold()
            and mapping["keyword_mapped_lt"].casefold() == mapped_lt.casefold()
        ):
            return False

    mappings.append(
        {
            "original_query": original,
            "translated_query": translated,
            "keyword_mapped_en": mapped_en,
            "keyword_mapped_lt": mapped_lt,
        }
    )
    save_keyword_mappings(mappings, path)
    return True


def append_keyword_mappings(
    mappings_to_add: list[dict],
    path: Path | None = None,
) -> list[dict]:
    """Append valid, deduplicated mappings once and return only newly added rows."""
    existing_mappings = load_keyword_mappings(path)
    mappings = list(existing_mappings)
    new_rows = []
    existing = {
        (
            mapping["original_query"].casefold(),
            mapping["keyword_mapped_en"].casefold(),
            mapping["keyword_mapped_lt"].casefold(),
        )
        for mapping in mappings
    }
    added = []

    for mapping in mappings_to_add:
        if not isinstance(mapping, dict):
            continue
        original = str(mapping.get("original_query", "")).strip()
        translated = str(mapping.get("translated_query", "")).strip()
        mapped_en = str(mapping.get("keyword_mapped_en", "")).strip()
        mapped_lt = str(mapping.get("keyword_mapped_lt", "")).strip()
        if not all((original, translated, mapped_en, mapped_lt)):
            continue
        key = (
            original.casefold(),
            mapped_en.casefold(),
            mapped_lt.casefold(),
        )
        if key in existing:
            continue
        row = {
            "original_query": original,
            "translated_query": translated,
            "keyword_mapped_en": mapped_en,
            "keyword_mapped_lt": mapped_lt,
        }
        new_rows.insert(0, row)
        added.append(row)
        existing.add(key)

    if new_rows:
        mappings = list(reversed(new_rows)) + mappings
        save_keyword_mappings(mappings, path)
    return added


def deduplicate_keyword_mappings(
    mappings: list[dict],
) -> tuple[list[dict], list[dict]]:
    """Keep the first row for each original_query and report later rows removed.

    JSON list position represents recency: new rows are prepended, so the
    lowest JSON-list index is the newest row. This helper keeps that row.
    """
    kept = []
    removed = []
    seen = set()

    for mapping in mappings:
        if not isinstance(mapping, dict):
            removed.append(mapping)
            continue
        original = str(mapping.get("original_query", "")).strip()
        if not original:
            removed.append(mapping)
            continue
        key = original.casefold()
        if key in seen:
            removed.append(mapping)
            continue
        seen.add(key)
        kept.append(mapping)

    return kept, removed


def deduplicate_keyword_mapping_file(
    path: Path | None = None,
) -> list[dict]:
    """Deduplicate the JSON file by original_query and save if it changed."""
    mappings = load_keyword_mappings(path)
    kept, removed = deduplicate_keyword_mappings(mappings)
    if removed:
        save_keyword_mappings(kept, path)
    return removed


def query_language(query: str) -> str:
    """Return lt when Lithuanian characters or Lithuanian-only words are present."""
    lower = query.lower()
    if any(character in lower for character in "ąčęėįšųūž"):
        return "lt"

    lithuanian_markers = {
        "ar", "ir", "jei", "kad", "kas", "koks", "kokia", "kiek",
        "darbuotojo", "darbuotojui", "darbdavio", "darbdavys",
        "atostogos", "sutarties", "nutraukimas",
    }
    words = set(re.findall(r"[a-ząčęėįšųūž]+", lower))
    if words & lithuanian_markers:
        return "lt"
    return "en"


def adjust_query_for_legal_terms(
    query: str,
    path: Path | None = None,
    language: str | None = None,
) -> tuple[str, list[dict]]:
    """Replace matched JSON keywords with the mapped legal term.

    Returns the adjusted query and the mapping rows that matched the query.
    """
    adjusted = query
    language = language or query_language(query)
    matched = []
    replacements: list[tuple[str, str]] = []

    for mapping in load_keyword_mappings(path):
        mapped = (
            mapping["keyword_mapped_lt"]
            if language == "lt"
            else mapping["keyword_mapped_en"]
        )
        source_terms = [
            str(mapping.get("original_query", "")).strip(),
            str(mapping.get("translated_query", "")).strip(),
        ]
        for source in source_terms:
            if source:
                replacements.append((source, mapped))

    # Longest phrases first prevent shorter terms from partially replacing them.
    for source, mapped in sorted(replacements, key=lambda item: len(item[0]), reverse=True):
        if not source or source.casefold() == mapped.casefold():
            continue
        pattern = rf"(?<!\w){re.escape(source)}(?!\w)"
        adjusted, count = re.subn(
            pattern,
            lambda _match: mapped,
            adjusted,
            flags=re.IGNORECASE,
        )
        if count:
            for mapping in load_keyword_mappings(path):
                original = str(mapping.get("original_query", "")).strip()
                translated = str(mapping.get("translated_query", "")).strip()
                if source.casefold() in {
                    original.casefold(),
                    translated.casefold(),
                }:
                    if mapping not in matched:
                        matched.append(mapping)

    adjusted = re.sub(r"\s+", " ", adjusted).strip()
    return adjusted, matched


def mapped_terms_for_query(
    query: str,
    path: Path | None = None,
) -> list[str]:
    folded_query = query.casefold()
    terms = []
    seen = set()
    for mapping in load_keyword_mappings(path):
        source_terms = (
            mapping["original_query"],
            mapping["translated_query"],
            mapping["keyword_mapped_en"],
            mapping["keyword_mapped_lt"],
        )
        for term in source_terms:
            folded_term = term.casefold()
            if folded_term in folded_query and folded_term not in seen:
                terms.extend([
                    mapping["keyword_mapped_en"],
                    mapping["keyword_mapped_lt"],
                ])
                seen.add(mapping["keyword_mapped_en"].casefold())
                seen.add(mapping["keyword_mapped_lt"].casefold())
                break
    deduplicated = []
    for term in terms:
        if term.casefold() not in {item.casefold() for item in deduplicated}:
            deduplicated.append(term)
    return deduplicated
