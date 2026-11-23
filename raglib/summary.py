"""Find the plain-English summary line in an answer and check how many words it has."""

from __future__ import annotations

import re

from raglib import config

# The model sometimes adds stars around the label or before the colon:
# **Meaning (not an official translation):** or *Meaning (not an official translation)*:
LABEL_PATTERN = re.compile(
    re.escape(config.SUMMARY_LABEL.rstrip(":")) + r"[*:]*",
    re.IGNORECASE,
)


def find_summary(answer: str) -> str | None:
    """Join every Meaning line into one text, or return None when there is no label.

    The text is on the same line as the label, or on the next line when the label
    stands alone. The model should write one line, but it sometimes writes one after each quote.
    """
    parts = []
    for match in LABEL_PATTERN.finditer(answer):
        lines = answer[match.end():].split("\n")
        text = lines[0].strip(" *")
        if not text and len(lines) > 1:
            text = lines[1].strip(" *")
        if text:
            parts.append(text)

    if not parts:
        return None
    return " ".join(parts)


def check_summary(answer: str, language: str, use_summary: bool, has_quote: bool = True) -> dict:
    """Count the summary words and say whether the length is inside the limits.

    An answer without a quote ("not found") has nothing to explain, so it gets
    "no quote" instead of "missing".
    """
    summary = find_summary(answer)
    words = None
    if summary is not None:
        words = len(summary.split())

    if not use_summary:
        status = "off"
    elif language != "en":
        status = "not needed"
    elif words is None and not has_quote:
        status = "no quote"
    elif words is None:
        status = "missing"
    elif words < config.SUMMARY_MIN_WORDS:
        status = "too short"
    elif words > config.SUMMARY_MAX_WORDS:
        status = "too long"
    else:
        status = "ok"

    return {
        "words": words,
        "status": status,
        "min_words": config.SUMMARY_MIN_WORDS,
        "max_words": config.SUMMARY_MAX_WORDS,
    }
