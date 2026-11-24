"""Find evidence quotes in an answer, check them against the law, add what is missing."""

from __future__ import annotations

import re
import unicodedata

from raglib import config
from raglib.answer import strip_thinking
from raglib.ollama_client import generate
from raglib.summary import find_summary

# A quote must follow an article number in square brackets: [133] "..."
# Straight and Lithuanian quotation marks are accepted.
QUOTE_PATTERN = re.compile(
    r'\[(\d{1,3}(?:¹)?)\]\s*[:.-]?\s*["„“”«»]\s*([^\n]+?)\s*["„“”«»]'
)
CITATION_PATTERN = re.compile(r"\[(\d{1,3}(?:¹)?)\]")
HEADING_PATTERN = re.compile(r"^\d{1,3}(?:¹)?\s+straipsnis\.")
SPACES_PATTERN = re.compile(r"\s+")
SENTENCE_END_PATTERN = re.compile(r"(?<=[.;:])\s+")
DIGIT_PATTERN = re.compile(r"\d")

MIN_QUOTE_CHARS = 40
MAX_QUOTE_CHARS = 350
MAX_FALLBACK_QUOTE_CHARS = 300


def squash_spaces(text: str) -> str:
    """Ignore line breaks and extra spaces when comparing a quote."""
    text = unicodedata.normalize("NFC", text)
    return SPACES_PATTERN.sub(" ", text).strip()


def verify_quote(quote: str, article: str, retrieved: list[dict]) -> bool:
    """True if the quote is a real part of the cited article's text."""
    needle = squash_spaces(quote)
    if not needle:
        return False

    for item in retrieved:
        if item["article"] == article and needle in squash_spaces(item["text"]):
            return True
    return False


def extract_quotes(answer: str, retrieved: list[dict]) -> list[dict]:
    """Find every "[article] ..." quotation and check it against the excerpts."""
    quotes = []

    for match in QUOTE_PATTERN.finditer(answer):
        article = match.group(1)
        quote = match.group(2).strip()
        quotes.append(
            {
                "article": article,
                "quote": quote,
                "verified": verify_quote(quote, article, retrieved),
                "added_by_program": False,
            }
        )

    return quotes


def cited_articles(answer: str) -> list[str]:
    """Article numbers cited in the answer, in order, without duplicates."""
    numbers = []
    for number in CITATION_PATTERN.findall(answer):
        if number not in numbers:
            numbers.append(number)
    return numbers


def choose_quote(item: dict) -> str:
    """Pick one short sentence from a passage, unchanged so it still verifies."""
    lines = item["text"].splitlines()
    if lines and HEADING_PATTERN.match(lines[0]):
        lines = lines[1:]
    body = " ".join(" ".join(lines).split())

    sentences = SENTENCE_END_PATTERN.split(body)
    candidates = []
    for sentence in sentences:
        sentence = sentence.strip()
        if MIN_QUOTE_CHARS <= len(sentence) <= MAX_QUOTE_CHARS:
            candidates.append(sentence)

    # A concrete number, age or time limit makes the best evidence.
    for sentence in candidates:
        if DIGIT_PATTERN.search(sentence):
            return sentence
    if candidates:
        return candidates[0]

    # No "..." is added: extra characters would make the quote fail verification.
    return body[:MAX_FALLBACK_QUOTE_CHARS].rsplit(" ", 1)[0]


def explain_quote(question: str, article: str, quote: str, answer_model: str) -> str:
    """Ask the model for one everyday-English explanation of an exact quote.

    The wording matches SUMMARY_RULE in config.py, so the two places should stay in sync.
    """
    prompt = (
        f"Question: {question}\n\n"
        f"This sentence is quoted word for word from article [{article}] of "
        f'the Lithuanian Labour Code:\n"{quote}"\n\n'
        "Explain what it means in simple everyday English, for someone with no "
        "legal knowledge. Avoid legal words and do not just translate word for word. "
        f"Use {config.SUMMARY_MIN_WORDS} to {config.SUMMARY_MAX_WORDS} words. "
        f'Start with "{config.SUMMARY_LABEL}". '
        "Do not put the explanation inside quotation marks."
    )
    system = (
        "You explain Lithuanian legal sentences in plain, everyday English. "
        "Do not use outside knowledge."
    )
    response = generate(prompt, system, answer_model)
    summary = strip_thinking(response.get("response") or "")
    if not summary:
        return (
            f"{config.SUMMARY_LABEL} the quote above is the exact wording of "
            f"article [{article}] of the Labour Code that this answer relies on."
        )
    return summary


def add_fallback_quote(
    question: str,
    answer: str,
    language: str,
    retrieved: list[dict],
    answer_model: str,
    use_summary: bool = True,
) -> tuple[str, dict | None]:
    """Add one exact quote from an article the answer cites.

    An answer that cites no article ("not found in the Code") gets no quote.
    """
    cited = cited_articles(answer)
    candidates = []
    for item in retrieved:
        if item["article"] in cited:
            candidates.append(item)
    if not candidates:
        return answer, None

    item = candidates[0]
    quote = choose_quote(item)
    if not quote:
        return answer, None

    evidence = f'\n\nEvidence (quoted from the law):\n[{item["article"]}] "{quote}"'
    # Only one summary per answer: keep the Meaning line the model already wrote.
    if language == "en" and use_summary and find_summary(answer) is None:
        evidence += "\n" + explain_quote(question, item["article"], quote, answer_model)

    quote_record = {
        "article": item["article"],
        "quote": quote,
        "verified": True,
        "added_by_program": True,
    }
    return answer.rstrip() + evidence, quote_record


def has_verified_quote(quotes: list[dict]) -> bool:
    for quote in quotes:
        if quote["verified"]:
            return True
    return False


def add_query_refinement_if_not_found(
    answer: str,
    language: str,
    quotes: list[dict],
) -> str:
    """Ask for a more specific question when no article answer was established."""
    if has_verified_quote(quotes):
        return answer
    if "please make" in answer.lower() or "patikslinkite" in answer.lower():
        return answer

    prompt = (
        "Please make the question more specific by adding the topic, person, "
        "period, dates or other details that may identify the relevant article."
        if language == "en"
        else "Patikslinkite klausimą, nurodydami temą, asmenį, laikotarpį, "
        "datas ar kitus duomenis, kurie padėtų rasti tinkamą straipsnį."
    )
    return answer.rstrip() + "\n\n" + prompt


def add_missing_meaning_line(
    question: str,
    answer: str,
    quotes: list[dict],
    answer_model: str,
) -> str:
    """An English answer should explain its Lithuanian quote (the summary, issue #18).

    If the answer has no summary line yet, ask the model for one.
    """
    if find_summary(answer) is not None:
        return answer

    for quote in quotes:
        if quote["verified"]:
            explanation = explain_quote(question, quote["article"], quote["quote"], answer_model)
            return answer.rstrip() + "\n" + explanation
    return answer


def check_quotes(
    question: str,
    answer_result: dict,
    answer_model: str,
    use_summary: bool = True,
) -> dict:
    """Return a copy of the answer result with checked quotes, adding what is missing."""
    answer = answer_result["answer"]
    original_answer = answer
    language = answer_result["language"]
    used_passages = answer_result["used_passages"]

    quotes = extract_quotes(answer, used_passages)

    if not has_verified_quote(quotes):
        answer, fallback_quote = add_fallback_quote(
            question, answer, language, used_passages, answer_model, use_summary
        )
        if fallback_quote is not None:
            quotes.append(fallback_quote)

    if language == "en" and use_summary:
        answer = add_missing_meaning_line(question, answer, quotes, answer_model)
    answer = add_query_refinement_if_not_found(answer, language, quotes)

    checked_result = dict(answer_result)
    checked_result["answer"] = answer
    checked_result["original_answer"] = original_answer
    checked_result["quotes"] = quotes
    return checked_result
