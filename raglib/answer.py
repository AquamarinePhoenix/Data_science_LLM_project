"""Build the prompt and ask the answer model. Its quotes are checked next, in quotes.py."""

from __future__ import annotations

import re

from raglib import config
from raglib.ollama_client import generate

LITHUANIAN_LETTERS = set("ąčęėįšųūž")
WORD_PATTERN = re.compile(r"[a-ząčęėįšųūž]+")
THINKING_PATTERN = re.compile(
    r"<think(?:ing)?>.*?</think(?:ing)?>", flags=re.DOTALL | re.IGNORECASE
)
MIN_SHORTENED_TEXT_CHARS = 200
TRUNCATED_MARK = "\n[...truncated]"

# Only function words decide the language. Legal terms do not count, because an
# English question can quote a Lithuanian term ("What is 'išeitinė išmoka'?") and
# must still get an English answer.
LITHUANIAN_WORDS = {
    "ar", "ir", "jei", "iki", "yra", "kad", "su", "iš", "ne", "o", "bei",
    "už", "per", "po", "nuo", "dėl", "kaip", "kuris", "kuri", "kurie",
    "kurios", "kurį", "kurią", "kurių", "kuriam", "kuriai", "privalo",
    "gali", "turi", "turėtų", "taip", "pat", "apie", "tik", "dar", "jau",
    "bus", "buvo", "būti", "būtų", "į", "kas", "ką", "kiek", "koks",
    "kokia", "kokį", "kada", "kur", "kodėl", "šis", "ši", "šie", "šios",
    "tas", "ta", "tie", "tos", "savo", "aš", "tu", "jis", "ji", "mes",
    "jūs", "jie", "jos", "man", "tau", "jam", "jai", "mus", "jus",
    "jiems", "joms", "reikia", "galima", "negalima", "esančių", "esantis",
}

ENGLISH_WORDS = {
    "what", "how", "many", "much", "is", "are", "was", "were", "does", "do",
    "did", "can", "could", "must", "should", "would", "the", "a", "an",
    "of", "for", "to", "in", "on", "at", "by", "with", "and", "or", "if",
    "when", "where", "why", "who", "whom", "whose", "which", "that", "this",
    "these", "those", "i", "me", "my", "we", "our", "you", "your", "he",
    "she", "it", "they", "them", "their", "there", "here", "not", "no",
    "yes", "am", "be", "been", "have", "has", "had", "from", "about",
}


def detect_language(text: str) -> str:
    """Return "lt" or "en" from function words; when unclear, English wins."""
    words = WORD_PATTERN.findall(text.lower())
    lithuanian_hits = 0
    english_hits = 0
    for word in words:
        if word in LITHUANIAN_WORDS:
            lithuanian_hits += 1
        if word in ENGLISH_WORDS:
            english_hits += 1

    if english_hits > lithuanian_hits:
        return "en"
    if lithuanian_hits > english_hits:
        return "lt"

    # No function words at all: Lithuanian letters mean a bare Lithuanian term.
    if lithuanian_hits == 0:
        for letter in text.lower():
            if letter in LITHUANIAN_LETTERS:
                return "lt"
    return "en"


def make_excerpt_block(item: dict, text: str | None = None) -> str:
    """Format one passage; the article number in brackets is what the model cites."""
    valid_to = item["valid_to"] or "?"
    if text is None:
        text = item["text"]
    return (
        f"[{item['article']}] Article {item['article']} - {item['title']}\n"
        f"File: {item['source_file']} "
        f"(valid {item['valid_from']} to {valid_to})\n"
        f"Text:\n{text}\n"
    )


def make_shortened_excerpt_block(item: dict) -> str:
    """Keep the start of a passage that is too long for the prompt on its own."""
    fixed_part = len(make_excerpt_block(item)) - len(item["text"])
    room = max(MIN_SHORTENED_TEXT_CHARS, config.MAX_CONTEXT_CHARS - fixed_part)
    short_text = item["text"][:room] + TRUNCATED_MARK
    return make_excerpt_block(item, short_text)


def build_prompt(
    question: str,
    retrieved: list[dict],
    version: dict,
    language: str,
) -> tuple[str, list[dict]]:
    """Build the user prompt and return the passages that fit.

    The character limit protects against Ollama silently cutting the context.
    """
    language_name = "English" if language == "en" else "Lithuanian"
    blocks = []
    used = []
    total_chars = 0

    for item in retrieved:
        block = make_excerpt_block(item)

        if total_chars + len(block) > config.MAX_CONTEXT_CHARS:
            # The model needs at least one excerpt, even a shortened one.
            if not used:
                blocks.append(make_shortened_excerpt_block(item))
                used.append(item)
            break

        blocks.append(block)
        used.append(item)
        total_chars += len(block)

    valid_to = version["valid_to"] or "?"
    prompt = (
        f"Question (in {language_name}): {question}\n\n"
        f"Code version used: {version['valid_from']} to {valid_to} "
        f"(file {version['name']})\n\n"
        f"Answer in {language_name}.\n\n"
        "Excerpts:\n\n" + "\n".join(blocks)
    )
    return prompt, used


def strip_thinking(answer: str) -> str:
    """Remove thinking tags and their content, if the model produced any."""
    return THINKING_PATTERN.sub("", answer).strip()


def ask_answer_model(
    question: str,
    retrieved: list[dict],
    version: dict,
    answer_model: str,
    use_summary: bool = True,
) -> dict:
    """Ask the answer model. Its quotes are not checked here."""
    language = detect_language(question)
    prompt, used_passages = build_prompt(question, retrieved, version, language)

    system_prompt = config.SYSTEM_PROMPT
    if not use_summary:
        system_prompt = config.SYSTEM_PROMPT_WITHOUT_SUMMARY

    response = generate(prompt, system_prompt, answer_model)

    answer = strip_thinking(response.get("response") or "")
    if not answer:
        raise RuntimeError(f"The answer model '{answer_model}' gave an empty answer.")

    return {
        "answer": answer,
        "language": language,
        "notice": config.NOT_LEGAL_ADVICE[language],
        "prompt": prompt,
        "used_passages": used_passages,
        "ollama_response": response,
    }


def make_no_relevant_answer_result(question: str) -> dict:
    """Return a bounded no-match result without calling the answer model."""
    language = detect_language(question)
    answer = (
        "No relevant passage was found in the Labour Code for this question."
        "\n\nPlease make the question more specific by adding the topic, person, "
        "period, dates or other details that may identify the relevant article."
        if language == "en"
        else "Pateiktame Darbo kodekse pagal šį klausimą nerelevantiška ištrauka "
        "nebuvo rasta."
        "\n\nPatikslinkite klausimą, nurodydami temą, asmenį, laikotarpį, "
        "datas ar kitus duomenis, kurie padėtų rasti tinkamą straipsnį."
    )
    return {
        "answer": answer,
        "language": language,
        "notice": config.NOT_LEGAL_ADVICE[language],
        "prompt": "",
        "used_passages": [],
        "ollama_response": {},
    }
