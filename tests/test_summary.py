from __future__ import annotations

import pytest

from raglib import config
from raglib.summary import check_summary, find_summary

LABEL = config.SUMMARY_LABEL


def words(count):
    return " ".join(["word"] * count)


def make_answer(summary_text):
    return f'Three months [36].\n\nEvidence (quoted from the law):\n[36] "Sakinys."\n{LABEL} {summary_text}'


@pytest.fixture(autouse=True)
def default_limits(monkeypatch):
    monkeypatch.setattr(config, "SUMMARY_MIN_WORDS", 15)
    monkeypatch.setattr(config, "SUMMARY_MAX_WORDS", 60)


# find_summary

def test_find_summary_returns_the_text_after_the_label():
    assert find_summary(make_answer("The father gets 30 days off.")) == "The father gets 30 days off."


def test_find_summary_returns_none_without_a_label():
    assert find_summary('Three months [36].\n[36] "Sakinys."') is None


def test_find_summary_reads_text_on_the_line_below_the_label():
    answer = f"Answer [36].\n{LABEL}\nThe father gets 30 days off."
    assert find_summary(answer) == "The father gets 30 days off."


def test_find_summary_stops_at_a_blank_line():
    answer = f"Answer [36].\n{LABEL} The father gets 30 days off.\n\nThis is general information."
    assert find_summary(answer) == "The father gets 30 days off."


def test_find_summary_ignores_the_case_of_the_label():
    answer = "Answer [36].\nmeaning (Not An Official Translation): Thirty days."
    assert find_summary(answer) == "Thirty days."


def test_find_summary_removes_markdown_stars_around_the_label():
    answer = f"Answer [36].\n**{LABEL}** Thirty days."
    assert find_summary(answer) == "Thirty days."


def test_find_summary_joins_several_meaning_lines():
    answer = f'Answer [36] [37].\n[36] "A."\n{LABEL} First part.\n\n[37] "B."\n{LABEL} Second part.'
    assert find_summary(answer) == "First part. Second part."


def test_find_summary_returns_none_for_an_empty_label():
    assert find_summary(f"Answer [36].\n{LABEL}") is None


# check_summary

def test_check_summary_ok_inside_the_limits():
    result = check_summary(make_answer(words(30)), "en", True)
    assert result == {"words": 30, "status": "ok", "min_words": 15, "max_words": 60}


def test_check_summary_limits_count_as_ok():
    assert check_summary(make_answer(words(15)), "en", True)["status"] == "ok"
    assert check_summary(make_answer(words(60)), "en", True)["status"] == "ok"


def test_check_summary_too_short():
    result = check_summary(make_answer(words(14)), "en", True)
    assert result["status"] == "too short"
    assert result["words"] == 14


def test_check_summary_too_long():
    result = check_summary(make_answer(words(61)), "en", True)
    assert result["status"] == "too long"
    assert result["words"] == 61


def test_check_summary_missing_in_an_english_answer():
    result = check_summary("The answer was not found.", "en", True)
    assert result["status"] == "missing"
    assert result["words"] is None


def test_check_summary_is_not_needed_for_a_lithuanian_answer():
    assert check_summary("Atsakymas [36].", "lt", True)["status"] == "not needed"


def test_check_summary_is_off_when_the_switch_is_off():
    assert check_summary(make_answer(words(30)), "en", False)["status"] == "off"


def test_check_summary_uses_the_limits_from_config(monkeypatch):
    monkeypatch.setattr(config, "SUMMARY_MIN_WORDS", 5)
    monkeypatch.setattr(config, "SUMMARY_MAX_WORDS", 10)
    result = check_summary(make_answer(words(12)), "en", True)
    assert result["status"] == "too long"
    assert result["min_words"] == 5
    assert result["max_words"] == 10


def test_find_summary_reads_only_the_meaning_line_when_lines_follow_without_a_blank_line():
    answer = f'Answer [36] [37].\n[36] "A."\n{LABEL} First part.\n[37] "B."\n{LABEL} Second part.'
    assert find_summary(answer) == "First part. Second part."


def test_find_summary_accepts_stars_before_the_colon():
    answer = "Answer [36].\n*Meaning (not an official translation)*: Thirty days."
    assert find_summary(answer) == "Thirty days."


def test_check_summary_says_no_quote_when_the_answer_has_no_quote():
    result = check_summary("The answer was not found.", "en", True, has_quote=False)
    assert result["status"] == "no quote"
    assert result["words"] is None
