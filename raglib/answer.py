"""Build the prompt and ask the answer model. Its quotes are checked next, in quotes.py."""

from __future__ import annotations

import json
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
ARTICLE_NUMBER_PATTERN = re.compile(r"^\d{1,3}¹?$")
ANSWER_FIELD_PATTERN = re.compile(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)')
EVIDENCE_HEADING = {
    "en": "Evidence (quoted from the law):",
    "lt": "Įrodymai (citata iš įstatymo):",
}
RETRY_NOTE = (
    "\n\nYour previous reply could not be used ({error}). Reply again with one "
    "complete JSON object that fits the schema. Keep the answer short."
)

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


def answer_schema(use_summary: bool) -> dict:
    """The JSON schema Ollama uses to constrain the answer model's reply."""
    properties = {
        "answer": {"type": "string"},
        "found": {"type": "boolean"},
        "articles": {"type": "array", "items": {"type": "string"}},
        "quotes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "article": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["article", "quote"],
            },
        },
    }
    if use_summary:
        properties["meaning"] = {"type": "string"}
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
    }


def clean_article(value) -> str:
    """ "36", 36, "[36]" and "36 str." all become "36"."""
    text = str(value).strip().strip("[]").strip()
    text = re.sub(r"\s*(?:straipsn\w*|str\.?|article)\s*", "", text, flags=re.IGNORECASE)
    return text.strip("[]. ")


def parse_structured_answer(text: str, use_summary: bool) -> dict:
    """Read the model's JSON reply and check it against the schema.

    Raises ValueError with a short reason when the reply cannot be used.
    """
    text = strip_thinking(text)
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"not valid JSON: {error.msg}") from error
    if not isinstance(data, dict):
        raise ValueError("the reply is not a JSON object")

    answer = data.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError('"answer" is missing or empty')
    found = data.get("found")
    if not isinstance(found, bool):
        raise ValueError('"found" must be true or false')
    articles = data.get("articles", [])
    if not isinstance(articles, list):
        raise ValueError('"articles" must be a list')
    quotes = data.get("quotes", [])
    if not isinstance(quotes, list):
        raise ValueError('"quotes" must be a list')
    meaning = data.get("meaning", "") if use_summary else ""
    if not isinstance(meaning, str):
        raise ValueError('"meaning" must be text')

    clean_articles = []
    for article in articles:
        article = clean_article(article)
        if ARTICLE_NUMBER_PATTERN.match(article) and article not in clean_articles:
            clean_articles.append(article)

    clean_quotes = []
    for quote in quotes:
        if not isinstance(quote, dict):
            raise ValueError('each quote must be {"article": ..., "quote": ...}')
        article = clean_article(quote.get("article", ""))
        quote_text = str(quote.get("quote", "")).strip().strip('"„“”«»').strip()
        if article and quote_text:
            clean_quotes.append({"article": article, "quote": quote_text})
            if article not in clean_articles and ARTICLE_NUMBER_PATTERN.match(article):
                clean_articles.append(article)

    meaning = meaning.strip()
    label = config.SUMMARY_LABEL.rstrip(":")
    if meaning.lower().startswith(label.lower()):
        meaning = meaning[len(label):].lstrip(" :*")

    return {
        "answer": answer.strip(),
        "found": found,
        "articles": clean_articles,
        "quotes": clean_quotes,
        "meaning": meaning,
    }


def render_structured_answer(structured: dict, language: str) -> str:
    """Turn the JSON reply into the text shown to the user and saved in the log."""
    parts = [structured["answer"]]
    uncited = [
        article for article in structured["articles"]
        if f"[{article}]" not in structured["answer"]
    ]
    if structured["found"] and uncited:
        label = "Articles" if language == "en" else "Straipsniai"
        parts.append(f"{label}: " + ", ".join(f"[{article}]" for article in uncited))
    if structured["quotes"]:
        lines = [EVIDENCE_HEADING[language]]
        for quote in structured["quotes"]:
            # One line per quote, so it can be read back like a free-text answer.
            one_line = " ".join(quote["quote"].split())
            lines.append(f'[{quote["article"]}] "{one_line}"')
        parts.append("\n".join(lines))
    text = "\n\n".join(parts)
    if structured["meaning"] and language == "en":
        text += f"\n{config.SUMMARY_LABEL} {structured['meaning']}"
    return text


def salvage_answer_text(text: str) -> str:
    """Best effort for a reply that is still broken after the retry, for example
    one cut off by the token limit: keep the "answer" field if it can be read."""
    text = strip_thinking(text)
    match = ANSWER_FIELD_PATTERN.search(text)
    if match:
        try:
            return json.loads(f'"{match.group(1)}"').strip()
        except json.JSONDecodeError:
            pass
    return text


def add_token_counts(responses: list[dict]) -> dict:
    """The last response, with the token counts of every attempt added up."""
    combined = dict(responses[-1])
    for key in ("prompt_eval_count", "eval_count"):
        combined[key] = sum(response.get(key, 0) or 0 for response in responses)
    return combined


def strip_thinking(answer: str) -> str:
    """Remove thinking tags and their content, if the model produced any."""
    return THINKING_PATTERN.sub("", answer).strip()


def system_prompt_for(use_summary: bool, structured_output: bool) -> str:
    """The JSON or plain-text system prompt, with or without the summary rule."""
    if structured_output:
        if use_summary:
            return config.SYSTEM_PROMPT
        return config.SYSTEM_PROMPT_WITHOUT_SUMMARY
    if use_summary:
        return config.TEXT_SYSTEM_PROMPT
    return config.TEXT_SYSTEM_PROMPT_WITHOUT_SUMMARY


def ask_answer_model(
    question: str,
    retrieved: list[dict],
    version: dict,
    answer_model: str,
    use_summary: bool = True,
    structured_output: bool | None = None,
) -> dict:
    """Ask the answer model. Its quotes are not checked here.

    structured_output (default: config.STRUCTURED_OUTPUT) chooses a JSON reply
    or a plain-text reply.
    """
    if structured_output is None:
        structured_output = config.STRUCTURED_OUTPUT
    language = detect_language(question)
    prompt, used_passages = build_prompt(question, retrieved, version, language)
    system_prompt = system_prompt_for(use_summary, structured_output)

    if not structured_output:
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
            "structured": None,
            "output_check": {"format": "text", "structured": False, "attempts": 1, "errors": []},
        }

    schema = answer_schema(use_summary)
    responses = []
    errors = []
    structured = None
    for attempt in range(config.ANSWER_ATTEMPTS):
        attempt_prompt = prompt
        if errors:
            attempt_prompt += RETRY_NOTE.format(error=errors[-1])
        response = generate(attempt_prompt, system_prompt, answer_model, schema)
        responses.append(response)
        try:
            structured = parse_structured_answer(response.get("response") or "", use_summary)
            break
        except ValueError as error:
            errors.append(str(error))

    if structured is not None:
        answer = render_structured_answer(structured, language)
    else:
        answer = salvage_answer_text(responses[-1].get("response") or "")
    if not answer:
        raise RuntimeError(f"The answer model '{answer_model}' gave an empty answer.")

    return {
        "answer": answer,
        "language": language,
        "notice": config.NOT_LEGAL_ADVICE[language],
        "prompt": prompt,
        "used_passages": used_passages,
        "ollama_response": add_token_counts(responses),
        "structured": structured,
        "output_check": {
            "format": "json",
            "structured": structured is not None,
            "attempts": len(responses),
            "errors": errors,
        },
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
        "structured": None,
        "output_check": {"format": "none", "structured": False, "attempts": 0, "errors": []},
    }
