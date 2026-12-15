from __future__ import annotations

import raglib.quotes
from raglib import config
from raglib.quotes import (
    add_fallback_quote,
    choose_quote,
    cited_articles,
    extract_quotes,
    verify_quote,
)

SENTENCE = "Tėvystės atostogos suteikiamos darbuotojui per tris mėnesius nuo vaiko gimimo."
PASSAGE = {
    "article": "36",
    "title": "Tėvystės atostogos",
    "text": "36 straipsnis. Tėvystės atostogos\n" + SENTENCE + " Kitas sakinys be skaičių yra ilgas pakankamai.",
}
RETRIEVED = [PASSAGE]


class FakeGenerate:
    def __init__(self):
        self.models = []
        self.prompts = []
        self.systems = []

    def __call__(self, prompt, system, answer_model):
        self.models.append(answer_model)
        self.prompts.append(prompt)
        self.systems.append(system)
        return {"response": "Meaning (not an official translation): fake.", "prompt_eval_count": 10, "eval_count": 5}


def test_quote_is_verified_ignoring_spaces_and_line_breaks():
    quote = "Tėvystės   atostogos suteikiamos\ndarbuotojui per tris mėnesius"
    assert verify_quote(quote, "36", RETRIEVED)


def test_quote_with_wrong_article_number_is_not_verified():
    assert not verify_quote(SENTENCE, "37", RETRIEVED)


def test_paraphrase_is_not_verified():
    assert not verify_quote("Tėvas gali gauti atostogas po vaiko gimimo", "36", RETRIEVED)


def test_extract_quotes_finds_straight_quotation_marks():
    answer = 'Atsakymas [36].\n[36] "Tėvystės atostogos suteikiamos darbuotojui"'
    quotes = extract_quotes(answer, RETRIEVED)
    assert len(quotes) == 1
    assert quotes[0]["article"] == "36"
    assert quotes[0]["quote"] == "Tėvystės atostogos suteikiamos darbuotojui"
    assert quotes[0]["verified"] is True
    assert quotes[0]["added_by_program"] is False


def test_extract_quotes_finds_lithuanian_quotation_marks():
    answer = "Įrodymas:\n[36] „Tėvystės atostogos suteikiamos darbuotojui“"
    quotes = extract_quotes(answer, RETRIEVED)
    assert len(quotes) == 1
    assert quotes[0]["quote"] == "Tėvystės atostogos suteikiamos darbuotojui"


def test_extract_quotes_marks_invented_quote_as_not_verified():
    quotes = extract_quotes('[36] "Išgalvotas sakinys apie nieką"', RETRIEVED)
    assert quotes[0]["verified"] is False


def test_cited_articles_keeps_order_without_duplicates():
    assert cited_articles("See [126], then [36] and again [126] and [36].") == ["126", "36"]


def test_cited_articles_handles_superscript_article_number():
    assert cited_articles("Rules in [72¹] and [5].") == ["72¹", "5"]


def test_choose_quote_returns_exact_sentence_from_passage():
    quote = choose_quote(PASSAGE)
    assert quote
    assert verify_quote(quote, "36", RETRIEVED)


def test_choose_quote_takes_first_sentence_when_none_has_a_digit():
    item = {
        "article": "7",
        "title": "Terminas",
        "text": (
            "7 straipsnis. Terminas\n"
            "Darbdavys privalo informuoti darbuotoją raštu iš anksto. "
            "Įspėjimo terminas yra keturiolika kalendorinių dienų."
        ),
    }
    quote = choose_quote(item)
    assert quote == "Darbdavys privalo informuoti darbuotoją raštu iš anksto."
    assert verify_quote(quote, "7", [item])


def test_choose_quote_prefers_sentence_with_digit():
    item = {
        "article": "7",
        "title": "Terminas",
        "text": (
            "7 straipsnis. Terminas\n"
            "Darbdavys privalo informuoti darbuotoją raštu iš anksto. "
            "Įspėjimo terminas yra 14 kalendorinių dienų."
        ),
    }
    assert "14" in choose_quote(item)


def test_fallback_adds_nothing_when_no_article_is_cited(monkeypatch):
    fake = FakeGenerate()
    monkeypatch.setattr(raglib.quotes, "generate", fake)
    answer = "Atsakymas nerastas pateiktuose straipsniuose."
    new_answer, record = add_fallback_quote("Klausimas?", answer, "lt", RETRIEVED, "model-a")
    assert new_answer == answer
    assert record is None
    assert fake.models == []


def test_fallback_for_lithuanian_adds_verified_quote_without_meaning_line(monkeypatch):
    fake = FakeGenerate()
    monkeypatch.setattr(raglib.quotes, "generate", fake)
    new_answer, record = add_fallback_quote("Klausimas?", "Atsakymas [36].", "lt", RETRIEVED, "model-a")
    assert record["article"] == "36"
    assert record["verified"] is True
    assert record["added_by_program"] is True
    assert verify_quote(record["quote"], "36", RETRIEVED)
    assert record["quote"] in new_answer
    assert "Meaning (not an official translation):" not in new_answer


def test_fallback_for_english_adds_meaning_line_using_given_model(monkeypatch):
    fake = FakeGenerate()
    monkeypatch.setattr(raglib.quotes, "generate", fake)
    new_answer, record = add_fallback_quote("How long?", "Answer [36].", "en", RETRIEVED, "model-b")
    assert "Meaning (not an official translation):" in new_answer
    assert record["added_by_program"] is True
    assert fake.models == ["model-b"]


# check_quotes

MEANING = "Meaning (not an official translation):"


def make_answer_result(answer, language):
    return {
        "answer": answer,
        "language": language,
        "notice": "Not legal advice.",
        "prompt": "the prompt",
        "used_passages": RETRIEVED,
        "ollama_response": {"eval_count": 5},
    }


def test_check_quotes_keeps_a_verified_lithuanian_answer_as_it_is(monkeypatch):
    fake = FakeGenerate()
    monkeypatch.setattr(raglib.quotes, "generate", fake)
    answer = f'Atsakymas [36].\n[36] "{SENTENCE}"'
    checked = raglib.quotes.check_quotes("Klausimas?", make_answer_result(answer, "lt"), "model-a")
    assert checked["answer"] == answer
    assert len(checked["quotes"]) == 1
    assert checked["quotes"][0]["verified"] is True
    assert fake.models == []


def test_check_quotes_keeps_the_other_result_fields(monkeypatch):
    monkeypatch.setattr(raglib.quotes, "generate", FakeGenerate())
    result = make_answer_result(f'Atsakymas [36].\n[36] "{SENTENCE}"', "lt")
    checked = raglib.quotes.check_quotes("Klausimas?", result, "model-a")
    for key in ("language", "notice", "prompt", "used_passages", "ollama_response"):
        assert checked[key] == result[key]


def test_check_quotes_returns_a_copy_and_leaves_the_input_alone(monkeypatch):
    monkeypatch.setattr(raglib.quotes, "generate", FakeGenerate())
    result = make_answer_result("Atsakymas [36].", "lt")
    checked = raglib.quotes.check_quotes("Klausimas?", result, "model-a")
    assert checked is not result
    assert result["answer"] == "Atsakymas [36]."
    assert "quotes" not in result
    assert checked["answer"] != "Atsakymas [36]."


def test_check_quotes_adds_a_fallback_quote_when_the_model_forgot_one(monkeypatch):
    monkeypatch.setattr(raglib.quotes, "generate", FakeGenerate())
    checked = raglib.quotes.check_quotes("Klausimas?", make_answer_result("Atsakymas [36].", "lt"), "model-a")
    added = [quote for quote in checked["quotes"] if quote["added_by_program"]]
    assert len(added) == 1
    assert added[0]["verified"] is True
    assert added[0]["quote"] in checked["answer"]


def test_check_quotes_replaces_an_invented_quote_with_a_fallback(monkeypatch):
    monkeypatch.setattr(raglib.quotes, "generate", FakeGenerate())
    answer = 'Atsakymas [36].\n[36] "Išgalvotas sakinys, kurio įstatyme nėra"'
    checked = raglib.quotes.check_quotes("Klausimas?", make_answer_result(answer, "lt"), "model-a")
    assert checked["quotes"][0]["verified"] is False
    assert checked["quotes"][-1]["added_by_program"] is True
    assert checked["quotes"][-1]["verified"] is True


def test_check_quotes_adds_the_meaning_line_to_an_english_answer_that_forgot_it(monkeypatch):
    fake = FakeGenerate()
    monkeypatch.setattr(raglib.quotes, "generate", fake)
    answer = f'Three months [36].\n[36] "{SENTENCE}"'
    checked = raglib.quotes.check_quotes("How long?", make_answer_result(answer, "en"), "model-b")
    assert MEANING in checked["answer"]
    assert checked["answer"].startswith(answer)
    assert fake.models == ["model-b"]


def test_check_quotes_does_not_repeat_a_meaning_line_the_model_wrote(monkeypatch):
    fake = FakeGenerate()
    monkeypatch.setattr(raglib.quotes, "generate", fake)
    answer = f'Three months [36].\n[36] "{SENTENCE}"\n{MEANING} the father may take leave.'
    checked = raglib.quotes.check_quotes("How long?", make_answer_result(answer, "en"), "model-b")
    assert checked["answer"] == answer
    assert fake.models == []


def test_check_quotes_adds_no_meaning_line_to_a_lithuanian_answer(monkeypatch):
    monkeypatch.setattr(raglib.quotes, "generate", FakeGenerate())
    answer = f'Atsakymas [36].\n[36] "{SENTENCE}"'
    checked = raglib.quotes.check_quotes("Klausimas?", make_answer_result(answer, "lt"), "model-a")
    assert "not an official translation" not in checked["answer"].lower()


def test_check_quotes_without_any_cited_article_requests_a_more_specific_query(monkeypatch):
    fake = FakeGenerate()
    monkeypatch.setattr(raglib.quotes, "generate", fake)
    answer = "Atsakymas nerastas pateiktuose straipsniuose."
    checked = raglib.quotes.check_quotes("Klausimas?", make_answer_result(answer, "lt"), "model-a")
    assert checked["answer"].startswith(answer)
    assert "Patikslinkite klausimą" in checked["answer"]
    assert checked["quotes"] == []
    assert fake.models == []


def test_check_quotes_without_any_cited_article_requests_enrichment_in_english(monkeypatch):
    monkeypatch.setattr(raglib.quotes, "generate", FakeGenerate())
    answer = "The exact answer was not found in the retrieved articles."
    checked = raglib.quotes.check_quotes("How long?", make_answer_result(answer, "en"), "model-a")
    assert checked["answer"].startswith(answer)
    assert "Please make the question more specific" in checked["answer"]


# summary switch and wording (issue #18)

def test_explain_quote_asks_for_everyday_words_within_the_limits(monkeypatch):
    fake = FakeGenerate()
    monkeypatch.setattr(raglib.quotes, "generate", fake)
    raglib.quotes.explain_quote("How long?", "36", SENTENCE, "model-b")
    assert "everyday" in fake.prompts[0]
    assert f"{config.SUMMARY_MIN_WORDS} to {config.SUMMARY_MAX_WORDS} words" in fake.prompts[0]
    assert MEANING in fake.prompts[0]


def test_fallback_without_summary_adds_no_meaning_line(monkeypatch):
    fake = FakeGenerate()
    monkeypatch.setattr(raglib.quotes, "generate", fake)
    new_answer, record = add_fallback_quote(
        "How long?", "Answer [36].", "en", RETRIEVED, "model-b", use_summary=False
    )
    assert MEANING not in new_answer
    assert record["added_by_program"] is True
    assert fake.models == []


def test_check_quotes_without_summary_adds_no_meaning_line_to_an_english_answer(monkeypatch):
    fake = FakeGenerate()
    monkeypatch.setattr(raglib.quotes, "generate", fake)
    answer = f'Three months [36].\n[36] "{SENTENCE}"'
    checked = raglib.quotes.check_quotes(
        "How long?", make_answer_result(answer, "en"), "model-b", use_summary=False
    )
    assert checked["answer"] == answer
    assert fake.models == []


def test_check_quotes_does_not_add_a_second_meaning_line_after_a_bold_label(monkeypatch):
    fake = FakeGenerate()
    monkeypatch.setattr(raglib.quotes, "generate", fake)
    answer = f'Three months [36].\n[36] "{SENTENCE}"\n*Meaning (not an official translation)*: the father may take leave.'
    checked = raglib.quotes.check_quotes("How long?", make_answer_result(answer, "en"), "model-b")
    assert checked["answer"] == answer
    assert fake.models == []


def test_explain_quote_backup_text_is_long_enough_when_the_model_returns_nothing(monkeypatch):
    monkeypatch.setattr(raglib.quotes, "generate", lambda prompt, system, model: {"response": ""})
    explanation = raglib.quotes.explain_quote("How long?", "36", SENTENCE, "model-b")
    assert explanation.startswith(MEANING)
    words = len(explanation[len(MEANING):].split())
    assert config.SUMMARY_MIN_WORDS <= words <= config.SUMMARY_MAX_WORDS


def test_check_quotes_keeps_one_meaning_line_when_it_adds_its_own_quote(monkeypatch):
    fake = FakeGenerate()
    monkeypatch.setattr(raglib.quotes, "generate", fake)
    answer = (
        'Three months [36].\n[36] "Išgalvotas sakinys, kurio įstatyme nėra"\n'
        f"{MEANING} the father may take leave for a few months."
    )
    checked = raglib.quotes.check_quotes("How long?", make_answer_result(answer, "en"), "model-b")
    assert checked["quotes"][-1]["added_by_program"] is True
    assert checked["answer"].count(MEANING) == 1
    assert fake.models == []


# structured answers and the number check

def make_structured_result(answer, language, quotes, found=True, articles=("36",)):
    result = make_answer_result(answer, language)
    result["structured"] = {
        "answer": answer,
        "found": found,
        "articles": list(articles),
        "quotes": quotes,
        "meaning": "",
    }
    return result


def test_check_quotes_uses_the_json_quotes(monkeypatch):
    fake = FakeGenerate()
    monkeypatch.setattr(raglib.quotes, "generate", fake)
    # A quote with inner quotation marks could not be read back from the text.
    result = make_structured_result(
        "Tris mėnesius [36].", "lt", [{"article": "36", "quote": SENTENCE}]
    )
    checked = raglib.quotes.check_quotes("Klausimas?", result, "model-a")
    assert checked["quotes"] == [
        {"article": "36", "quote": SENTENCE, "verified": True, "added_by_program": False}
    ]
    assert fake.models == []


def test_check_quotes_adds_no_fallback_quote_when_json_says_not_found(monkeypatch):
    monkeypatch.setattr(raglib.quotes, "generate", FakeGenerate())
    result = make_structured_result(
        "Atsakymo ištraukose nėra [36].", "lt", [], found=False, articles=()
    )
    checked = raglib.quotes.check_quotes("Klausimas?", result, "model-a")
    assert checked["quotes"] == []
    assert "Patikslinkite klausimą" in checked["answer"]


def test_check_quotes_adds_a_fallback_quote_from_the_json_articles(monkeypatch):
    monkeypatch.setattr(raglib.quotes, "generate", FakeGenerate())
    result = make_structured_result("Tris mėnesius.", "lt", [])
    checked = raglib.quotes.check_quotes("Klausimas?", result, "model-a")
    assert [quote["added_by_program"] for quote in checked["quotes"]] == [True]


def test_check_quotes_warns_about_a_number_that_is_not_in_the_cited_article(monkeypatch):
    monkeypatch.setattr(raglib.quotes, "generate", FakeGenerate())
    answer = f'Per šešis mėnesius [36].\n[36] "{SENTENCE}"'
    checked = raglib.quotes.check_quotes("Klausimas?", make_answer_result(answer, "lt"), "model-a")
    assert checked["number_check"]["ok"] is False
    assert checked["number_check"]["unsupported"] == ["6"]
    assert checked["number_check"]["checked_articles"] == ["36"]
    assert checked["answer"].endswith(
        raglib.quotes.NUMBER_WARNING["lt"].format(numbers="6")
    )


def test_check_quotes_accepts_numbers_from_the_cited_article(monkeypatch):
    monkeypatch.setattr(raglib.quotes, "generate", FakeGenerate())
    answer = f'Per 3 mėnesius [36].\n[36] "{SENTENCE}"'
    checked = raglib.quotes.check_quotes("Klausimas?", make_answer_result(answer, "lt"), "model-a")
    assert checked["number_check"] == {
        "ok": True, "numbers": ["3"], "unsupported": [], "checked_articles": ["36"],
    }
    assert checked["answer"] == answer


def test_number_from_an_article_the_answer_does_not_cite_is_not_accepted(monkeypatch):
    monkeypatch.setattr(raglib.quotes, "generate", FakeGenerate())
    other = {"article": "41", "title": "Kita", "text": "41 straipsnis. Kita\nTerminas yra šeši mėnesiai."}
    result = make_answer_result(f'Per šešis mėnesius [36].\n[36] "{SENTENCE}"', "lt")
    result["used_passages"] = [PASSAGE, other]
    checked = raglib.quotes.check_quotes("Klausimas?", result, "model-a")
    assert checked["number_check"]["unsupported"] == ["6"]


def test_quote_with_an_added_period_after_part_of_a_sentence_is_verified():
    part = SENTENCE.split(" nuo ")[0] + "."
    assert verify_quote(part, "36", RETRIEVED) is True


def test_fallback_quote_for_a_lithuanian_answer_has_a_lithuanian_heading(monkeypatch):
    monkeypatch.setattr(raglib.quotes, "generate", FakeGenerate())
    answer, _ = add_fallback_quote("Klausimas?", "Atsakymas [36].", "lt", RETRIEVED, "model-a")
    assert "Įrodymai (citata iš įstatymo):" in answer
    assert "Evidence" not in answer


def test_fallback_quote_goes_under_an_existing_evidence_heading(monkeypatch):
    monkeypatch.setattr(raglib.quotes, "generate", FakeGenerate())
    start = 'Atsakymas [36].\n\nĮrodymai (citata iš įstatymo):\n[36] "Išgalvota"'
    answer, _ = add_fallback_quote("Klausimas?", start, "lt", RETRIEVED, "model-a")
    assert answer.count("Įrodymai") == 1


def test_quote_whose_first_letter_was_capitalised_is_verified():
    text = "Teisę turi darbuotojas, auginantis vaiką iki aštuonerių metų, ir kiti."
    passage = {"article": "40", "title": "x", "text": text}
    quote = "Darbuotojas, auginantis vaiką iki aštuonerių metų."
    assert verify_quote(quote, "40", [passage]) is True


def test_quote_with_another_changed_letter_is_not_verified():
    text = "Teisę turi darbuotojas, auginantis vaiką iki aštuonerių metų, ir kiti."
    passage = {"article": "40", "title": "x", "text": text}
    assert verify_quote("darbuotojas, auginantis vaiką iki aštuonių metų", "40", [passage]) is False


def test_text_answer_still_gets_the_number_check(monkeypatch):
    monkeypatch.setattr(raglib.quotes, "generate", FakeGenerate())
    result = make_answer_result(f'Per šešis mėnesius [36].\n[36] "{SENTENCE}"', "lt")
    result["structured"] = None
    checked = raglib.quotes.check_quotes("Klausimas?", result, "model-a")
    assert checked["quotes"][0]["verified"] is True
    assert checked["number_check"]["unsupported"] == ["6"]
