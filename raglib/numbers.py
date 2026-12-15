"""Check that every number in an answer also appears in the law text it cites.

Small models sometimes change a number while copying it, for example they read
"aštuoniolikos" (18) as 16. Numbers are compared as values, so "18", "eighteen"
and "aštuoniolikos metų" all count as 18.
"""

from __future__ import annotations

import re
import unicodedata

# Article, paragraph and point references are citations, not facts to check.
REFERENCE_PATTERNS = (
    re.compile(r"\[\d{1,3}¹?\]"),
    re.compile(
        r"\b\d{1,3}¹?\s*(?:str\.|straipsn\w*|dal\w*|punkt\w*|p\.)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:article|paragraph|point|section|part|art\.)\s*\d{1,3}¹?",
        re.IGNORECASE,
    ),
)
DATE_PATTERN = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
DIGIT_PATTERN = re.compile(r"(?<![\w.,])(\d+(?:[.,]\d+)?)(?![\w])")
WORD_PATTERN = re.compile(r"[a-ząčęėįšųūž]+(?:-[a-z]+)?")

# Lithuanian cardinal numbers change their ending with the case, so each one is
# matched by its stem plus an ending. Longer stems come first, so "keturiolika"
# is 14 and not 4, and "dvidešimt" is 20 and not 2.
LT_ENDINGS = r"(?:i|ių|iems|is|iais|iuose|ios|ias|ioms|iomis|iose)"
LT_COLLECTIVE_ENDINGS = r"(?:i|ių|iems|ius|iais|iuose|ios|ias|ioms|iomis|iose)"
LITHUANIAN_NUMBERS = [
    (r"(?:vienuo)lik\w*", 11),
    (r"dvylik\w*", 12),
    (r"trylik\w*", 13),
    (r"keturiolik\w*", 14),
    (r"penkiolik\w*", 15),
    (r"šešiolik\w*", 16),
    (r"septyniolik\w*", 17),
    (r"aštuoniolik\w*", 18),
    (r"devyniolik\w*", 19),
    (r"dvidešim\w*", 20),
    (r"trisdešim\w*", 30),
    (r"keturiasdešim\w*", 40),
    (r"penkiasdešim\w*", 50),
    (r"šešiasdešim\w*", 60),
    (r"septyniasdešim\w*", 70),
    (r"aštuoniasdešim\w*", 80),
    (r"devyniasdešim\w*", 90),
    (r"dešim(?:t|ties|čiai|tį|čia|tyje|tys|čių|tims)", 10),
    (r"šimt(?:as|o|ui|ą|u|e|ai|ų|ams|us|ais|uose)", 100),
    (r"tūkstan\w*", 1000),
    (r"(?:vienas|viena|vieno|vienos|vienam|vienai|vieną|vienu|viename|vienoje)", 1),
    (r"(?:vieneri|vienerių|vieneriems|vienerius|vieneriais|vienerios|vienerias)", 1),
    (r"(?:du|dvi|dviejų|dviem|dvejų|dveji|dvejiems|dvejus|dvejais|dvejos|dvejas|dvejomis|dvejose)", 2),
    (r"(?:trys|trijų|trims|tris|trimis|trijuose|trijose|treji|trejų|trejiems|trejus|trejais|trejos|trejas|trejomis)", 3),
    (r"keturi(?:|ų|ems|s|ais|uose|os|as|oms|omis|ose)", 4),
    (rf"ketver{LT_COLLECTIVE_ENDINGS}", 4),
    (rf"penk{LT_ENDINGS}", 5),
    (rf"penker{LT_COLLECTIVE_ENDINGS}", 5),
    (rf"šeš{LT_ENDINGS}", 6),
    (rf"šešer{LT_COLLECTIVE_ENDINGS}", 6),
    (rf"septyn{LT_ENDINGS}", 7),
    (rf"septyner{LT_COLLECTIVE_ENDINGS}", 7),
    (rf"aštuon{LT_ENDINGS}", 8),
    (rf"aštuoner{LT_COLLECTIVE_ENDINGS}", 8),
    (rf"devyn{LT_ENDINGS}", 9),
    (rf"devyner{LT_COLLECTIVE_ENDINGS}", 9),
]
LITHUANIAN_NUMBER_PATTERNS = [
    (re.compile(rf"^(?:{pattern})$"), value) for pattern, value in LITHUANIAN_NUMBERS
]

ENGLISH_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
    "thousand": 1000,
}
MULTIPLIERS = {100, 1000}

# Written before the cardinal numbers are read, so "one and a half" is not 1.
FRACTION_WORDS = [
    (re.compile(r"\bone and a half\b"), "1.5"),
    (re.compile(r"\bpusantr\w*"), "1.5"),
    (re.compile(r"\b(?:double|twice)\b"), "2"),
    (re.compile(r"\bdvigub\w*"), "2"),
]


def remove_references(text: str) -> str:
    """Drop article references and dates, which are not facts of the answer."""
    for pattern in REFERENCE_PATTERNS:
        text = pattern.sub(" ", text)
    return DATE_PATTERN.sub(" ", text)


def word_value(word: str) -> int | None:
    """The value of one number word, or None when the word is not a number."""
    if word in ENGLISH_NUMBERS:
        return ENGLISH_NUMBERS[word]
    if "-" in word:
        # English "twenty-four"
        parts = word.split("-")
        if all(part in ENGLISH_NUMBERS for part in parts):
            return sum(ENGLISH_NUMBERS[part] for part in parts)
        return None
    for pattern, value in LITHUANIAN_NUMBER_PATTERNS:
        if pattern.match(word):
            return value
    return None


def word_numbers(text: str) -> set[float]:
    """Numbers written as words. Neighbouring number words make one number:
    "vieną šimtą šešiasdešimt aštuonias" is 168, "twenty four" is 24.

    A lone "one" / "vienas" is skipped: it is too common ("one of the parents",
    "vienas iš tėvų") to be a useful fact to check.
    """
    numbers = set()
    current = None
    words_in_run = 0

    def finish_run() -> None:
        if current is not None and not (current == 1 and words_in_run == 1):
            numbers.add(float(current))

    for match in WORD_PATTERN.finditer(text.lower()):
        word = match.group(0)
        value = word_value(word)
        if value is None:
            if word == "and" and current is not None:
                continue  # "one hundred and sixty"
            finish_run()
            current = None
            words_in_run = 0
            continue
        words_in_run += 1
        if value in MULTIPLIERS:
            current = max(current or 1, 1) * value
        else:
            current = (current or 0) + value
    finish_run()
    return numbers


def digit_numbers(text: str) -> set[float]:
    numbers = set()
    for match in DIGIT_PATTERN.finditer(text):
        numbers.add(float(match.group(1).replace(",", ".")))
    return numbers


def find_numbers(text: str) -> set[float]:
    """Every number in the text, written with digits or as words."""
    text = unicodedata.normalize("NFC", remove_references(text)).lower()
    for pattern, value in FRACTION_WORDS:
        text = pattern.sub(f" {value} ", text)
    return digit_numbers(text) | word_numbers(text)


def format_number(value: float) -> str:
    return str(int(value)) if value.is_integer() else str(value)


def check_numbers(answer_text: str, cited_texts: list[str], question: str = "") -> dict:
    """Numbers in the answer that are neither in the cited law text nor in the question.

    Numbers from the question are allowed, because an answer may repeat them
    ("12 hours is more than the 11-hour limit").
    """
    answer_numbers = find_numbers(answer_text)
    allowed = find_numbers(question)
    for text in cited_texts:
        allowed |= find_numbers(text)

    unsupported = sorted(answer_numbers - allowed)
    return {
        "ok": not unsupported,
        "numbers": [format_number(value) for value in sorted(answer_numbers)],
        "unsupported": [format_number(value) for value in unsupported],
    }
